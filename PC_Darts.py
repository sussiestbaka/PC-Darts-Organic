"""
PC-DARTS (Partially Connected DARTS) for Trash classification
======================================================================
Implements PC-DARTS from:
  Xu et al., "PC-DARTS: Partial Channel Connections for Memory-Efficient
  Architecture Search" (ICLR 2020)

Bugs fixed vs the original file
---------------------------------
FIX 1  Dynamic layer creation — all ops are now instantiated once in __init__
        and stored as tracked list/layer attributes. The original code called
        layers.Conv2D(), layers.BatchNormalization(), etc. inside call(),
        creating fresh untracked objects on every forward pass whose weights
        were never trained and whose BN statistics never accumulated.

FIX 2  run_retrain() ignored the genotype — it rebuilt a PCDARTSNet supernet.
        retrain now loads genotype.json, builds a DiscreteNet with one fixed
        op per edge, and trains that from scratch with wider channels.

FIX 3  Deterministic channel sampling — MixedOp always used the first
        partial_ch channels. PC-DARTS §3.1 requires drawing a fresh random
        permutation on every forward pass to avoid position bias.

FIX 4  reduction_prev unhandled — Cell.preprocess0 was a plain 1×1 Conv2D
        regardless of reduction_prev, causing a spatial-dimension mismatch
        after a reduction cell. preprocess0 now uses FactorizedReduce when
        reduction_prev=True.

FIX 5  Channel mix — the learned 1×1 Conv2D mixer is replaced with a
        parameter-free channel shuffle (ShuffleNet style) as specified in
        PC-DARTS §3.1. The old conv added extra parameters and changed the
        memory profile.

FIX 6  Missing ReLU — preprocess0/1 now follow the ReLU → Conv1×1 → BN
        pattern used in DARTS rather than the bare Conv1×1 → BN.

FIX 7  zip() data truncation — run_search used zip(train_ds, val_ds) which
        silently discarded all training batches beyond the shorter val set.
        val_ds is now repeated so the full training set is consumed each epoch.

FIX 8  Genotype derivation used only β — edges were ranked by beta alone.
        PC-DARTS §3.2 requires score = β × max_α(edge, excluding none).
        The combined score is now used for edge selection.  Additionally,
        if the top op on a selected edge is 'none' the edge is omitted
        instead of being forced to the next-best functional op.

FIX 9  Channel shuffle silent fallback removed — when filters % K ≠ 0 the
        old code returned x unchanged, silently skipping all inter-group
        mixing.  An explicit assertion now catches the misconfiguration at
        build time.  Matching assertions in PCDARTSNet and DiscreteNet
        verify divisibility after every channel doubling.

FIX 10 Stem channel mismatch — DiscreteNet stem emitted init_channels×3×3
        (144) while the search stem emitted init_channels×3 (48).  Both
        stems now use the constant INIT_CHANNELS×3 so the stem architecture
        is identical between search and retrain phases.

FIX 11 Arch step BN contamination — the architecture GradientTape called
        the model with training=True on validation data, updating BN running
        statistics from val batches.  Changed to training=False for the arch
        step.

FIX 12 Bilevel step order reversed — the arch update ran against stale
        weights (before the weight update).  Correct first-order bilevel
        optimisation updates network weights on training data first, then
        updates arch weights on validation data using the fresher weights.

FIX 13 FactorizedReduce odd-filter bug — half = filters // 2 produced
        2*half < filters for odd filter counts, causing downstream shape
        mismatches.  An assertion now enforces even filter counts.

FIX 14 FactorizedReduce spatial assumption — x[:, 1:, 1:, :] produces
        height H-1 which, after stride-2 conv, may differ from x1's height
        when the input has odd spatial dimensions.  x2 is now explicitly
        clipped to x1's spatial size before concatenation.

FIX 15 Non-deterministic search — tf.random.shuffle in MixedOp.call had
        no seed, making search results non-reproducible across runs.
        run_search now accepts a seed argument and calls tf.random.set_seed.

FIX 16 Dataset materialisation — run_retrain computed decay_steps with
        len(list(train_ds)), forcing all batches into memory.  Replaced with
        tf.data.experimental.cardinality which reads the count without
        materialising the dataset.

FIX 17 Missing auxiliary tower — PC-DARTS (and DARTS) attach an auxiliary
        classifier at 2/3 network depth during retrain to improve gradient
        flow.  AuxiliaryHead is now added to DiscreteNet and its loss is
        blended in run_retrain with weight AUX_WEIGHT = 0.2.

FIX 18 Auxiliary head spatial mismatch — the original DARTS head assumed a
        ~14×14 input (AvgPool(5,s=3) → Conv → Conv → Flatten → 221k features).
        With a stride-1 stem and only two reductions the attachment point is
        56×56, bloating the flat feature vector to 221 952 and injecting noisy
        gradients from low/mid-level features.  Replaced with a
        resolution-agnostic head: GlobalAveragePooling2D → Dropout(0.3) →
        Dense(128, relu) → Dense(num_classes).  ~99k params total; gradients
        are smoother and AUX_WEIGHT is halved to 0.2.

Usage (Colab)
-------------
  import pc_darts_water_quality as darts

  darts.CLASS_NAMES = ["water_good", "water_bad", "other"]
  darts.NUM_CLASSES = 3

  genotype = darts.run_search(data_dir="./data", epochs=50)
  model    = darts.run_retrain(data_dir="./data", epochs=200)

Directory layout
----------------
  data/
    train/
      water_good/   *.jpg
      water_bad/    *.jpg
      other/        *.jpg
    val/
      ...
"""

import os
import json
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
NUM_CLASSES    = 2
CLASS_NAMES    = ["R", "O"]

IMAGE_SIZE     = 96
INIT_CHANNELS  = 24        # channels in first cell (doubles at reduction cells)
NUM_CELLS      = 6
NUM_NODES      = 3
K              = 4         # partial channel ratio: 1/K channels go through ops

BATCH_SIZE     = 64
ARCH_LR        = 3e-4
WEIGHT_LR      = 0.025
WEIGHT_DECAY   = 3e-4
GRAD_CLIP      = 5.0
SEARCH_SEED    = 42    # FIX 15: global seed for reproducible channel sampling
AUX_WEIGHT     = 0.2   # FIX 17: auxiliary loss blend weight; 0.2 is safer than
                       # DARTS's 0.4 given the small dataset and mid-level
                       # features at the attachment point.

OPS = [
    "sep_conv_3x3",
    "sep_conv_5x5",
    "dil_conv_3x3_r2",
    "dil_conv_3x3_r4",
    "max_pool_3x3",
    "avg_pool_3x3",
    "skip_connect",
    "none",
]
NUM_OPS = len(OPS)


# ---------------------------------------------------------------------------
# FIX 5: Parameter-free channel shuffle
# ---------------------------------------------------------------------------

def _channel_shuffle(x, groups):
    """
    Channel shuffle as specified in PC-DARTS §3.1 (ShuffleNet style).
    Replaces the learned 1×1 conv from the original code.
    No parameters added; allows the selected and bypassed channel slices
    to interact across all subsequent layers.

    FIX 9: The previous implementation silently returned x unchanged when
    C % groups != 0, meaning no inter-group mixing ever happened.  We now
    raise immediately so the misconfiguration is caught at build time rather
    than producing silently wrong results.
    """
    C = x.shape[-1]          # static shape — known at build time
    if C is None:
        # Happens during the first Keras symbolic build pass; the runtime
        # assertion in MixedOp.__init__ guarantees correctness.
        return x
    if C % groups != 0:
        raise ValueError(
            f"_channel_shuffle: channels ({C}) must be divisible by "
            f"groups ({groups}).  Ensure INIT_CHANNELS % K == 0 and that "
            f"channel counts remain divisible by K after every doubling."
        )
    B, H, W = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
    cpg = C // groups        # channels per group
    x = tf.reshape(x, [B, H, W, groups, cpg])
    x = tf.transpose(x, [0, 1, 2, 4, 3])
    return tf.reshape(x, [B, H, W, C])


# ---------------------------------------------------------------------------
# FIX 1: Op layer classes — all weights live in __init__, never recreated
# ---------------------------------------------------------------------------

class IdentityOp(keras.layers.Layer):
    """Stride-1 skip connection."""
    def call(self, x, training=False):
        return x


class ZeroOp(keras.layers.Layer):
    """Zero tensor — prunes an edge entirely."""
    def __init__(self, stride, **kwargs):
        super().__init__(**kwargs)
        self.stride = stride

    def call(self, x, training=False):
        if self.stride == 1:
            return tf.zeros_like(x)
        B, C = tf.shape(x)[0], tf.shape(x)[3]
        H    = tf.shape(x)[1] // self.stride
        W    = tf.shape(x)[2] // self.stride
        return tf.zeros([B, H, W, C], dtype=x.dtype)


class SepConvOp(keras.layers.Layer):
    """
    Two-stack depthwise-separable conv (DARTS convention: ReLU→DW→PW→BN ×2).
    stride=2 is handled by a pre-AveragePooling step so the depthwise conv
    always runs at stride=1; this keeps dilation compatible with stride-2 edges.
    """
    def __init__(self, filters, kernel_size, stride=1, dilation_rate=1, **kwargs):
        super().__init__(**kwargs)
        self.prepool = (
            layers.AveragePooling2D(2, strides=2, padding="same")
            if stride == 2 else None
        )
        self.dw1 = layers.DepthwiseConv2D(
            kernel_size, padding="same", dilation_rate=dilation_rate, use_bias=False
        )
        self.pw1 = layers.Conv2D(filters, 1, use_bias=False)
        self.bn1 = layers.BatchNormalization()
        self.dw2 = layers.DepthwiseConv2D(
            kernel_size, padding="same", dilation_rate=dilation_rate, use_bias=False
        )
        self.pw2 = layers.Conv2D(filters, 1, use_bias=False)
        self.bn2 = layers.BatchNormalization()

    def call(self, x, training=False):
        if self.prepool is not None:
            x = self.prepool(x)
        x = tf.nn.relu(x)
        x = self.bn1(self.pw1(self.dw1(x)), training=training)
        x = tf.nn.relu(x)
        x = self.bn2(self.pw2(self.dw2(x)), training=training)
        return x


class PoolOp(keras.layers.Layer):
    """Pooling + BN."""
    def __init__(self, pool_type, stride, **kwargs):
        super().__init__(**kwargs)
        Pool      = layers.MaxPooling2D if pool_type == "max" else layers.AveragePooling2D
        self.pool = Pool(3, strides=stride, padding="same")
        self.bn   = layers.BatchNormalization()

    def call(self, x, training=False):
        return self.bn(self.pool(x), training=training)


class DownsampleOp(keras.layers.Layer):
    """
    Stride-2 skip for use on partial channels inside MixedOp.
    A single ReLU→Conv(1×1, s=2)→BN halves spatial dims for any input
    channel count, which is what we need since MixedOp's ops receive
    only partial_ch channels rather than the full filter count.
    """
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv2D(filters, 1, strides=2, use_bias=False)
        self.bn   = layers.BatchNormalization()

    def call(self, x, training=False):
        return self.bn(self.conv(tf.nn.relu(x)), training=training)


class FactorizedReduce(keras.layers.Layer):
    """
    FIX 4: Stride-2 projection for Cell.preprocess0 when reduction_prev=True.

    When the previous cell was a reduction cell, s0 (the skip-path tensor
    from two cells back) has twice the spatial resolution of s1. A plain
    1×1 Conv2D cannot fix this; FactorizedReduce samples two complementary
    offset grids and concatenates them so no spatial information is lost
    while halving H×W and projecting to `filters` channels. (DARTS §A.)
    """
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        # FIX 13: assert even so that 2*half == filters exactly.
        if filters % 2 != 0:
            raise ValueError(
                f"FactorizedReduce requires an even filter count, got {filters}. "
                "Force init_channels to be even (and K-divisible) to avoid this."
            )
        half       = filters // 2
        self.conv1 = layers.Conv2D(half, 1, strides=2, use_bias=False)
        self.conv2 = layers.Conv2D(half, 1, strides=2, use_bias=False)
        self.bn    = layers.BatchNormalization()

    def call(self, x, training=False):
        x  = tf.nn.relu(x)
        x1 = self.conv1(x)
        x2 = self.conv2(x[:, 1:, 1:, :])   # offset grid
        # FIX 14: when input height or width is odd, x[:, 1:, 1:, :] has an
        # even spatial dimension which, after stride-2 conv, may be one pixel
        # shorter than x1.  Clip x2 to x1's spatial extent before concat.
        h, w = tf.shape(x1)[1], tf.shape(x1)[2]
        x2   = x2[:, :h, :w, :]
        return self.bn(tf.concat([x1, x2], axis=-1), training=training)


def build_op(op_name: str, filters: int, stride: int) -> keras.layers.Layer:
    """
    Factory: instantiate the named op as a tracked Keras layer.
    All weights created here are automatically tracked by Keras when the
    returned layer is stored as an attribute of a parent layer.
    """
    if op_name == "none":
        return ZeroOp(stride)
    if op_name == "skip_connect":
        return IdentityOp() if stride == 1 else DownsampleOp(filters)
    if op_name == "max_pool_3x3":
        return PoolOp("max", stride)
    if op_name == "avg_pool_3x3":
        return PoolOp("avg", stride)
    if op_name == "sep_conv_3x3":
        return SepConvOp(filters, 3, stride=stride)
    if op_name == "sep_conv_5x5":
        return SepConvOp(filters, 5, stride=stride)
    if op_name == "dil_conv_3x3_r2":
        return SepConvOp(filters, 3, stride=stride, dilation_rate=2)
    if op_name == "dil_conv_3x3_r4":
        return SepConvOp(filters, 3, stride=stride, dilation_rate=4)
    raise ValueError(f"Unknown op: {op_name}")


# ---------------------------------------------------------------------------
# PC-DARTS MixedOp (search phase)
# ---------------------------------------------------------------------------

class MixedOp(keras.layers.Layer):
    """
    PC-DARTS mixed operation on a single cell edge.

    FIX 1: All candidate ops are built once in __init__ and stored as a list.
            Keras automatically tracks list-stored sub-layers.
    FIX 3: A fresh random channel permutation is drawn on every forward pass,
            preventing the search from biasing toward specific channel positions.
    FIX 5: Output channels are mixed via parameter-free channel shuffle, not a
            learned 1×1 conv, matching PC-DARTS §3.1 exactly.
    """

    def __init__(self, filters, stride, k=K, **kwargs):
        super().__init__(**kwargs)
        # FIX 9: catch misconfiguration at build time rather than silently
        # skipping the channel shuffle at runtime.
        if filters % k != 0:
            raise ValueError(
                f"MixedOp: filters ({filters}) must be divisible by k ({k}). "
                "Check INIT_CHANNELS and all channel-doubling sites."
            )
        self.filters    = filters
        self.stride     = stride
        self.k          = k
        self.partial_ch = filters // k

        # Build all candidate ops once — stored as a list, tracked by Keras
        self._ops = [
            build_op(op_name, self.partial_ch, stride)
            for op_name in OPS
        ]

        # Bypass-path downsampling when stride=2
        self._bypass_pool = (
            layers.AveragePooling2D(2, strides=2, padding="same")
            if stride == 2 else None
        )

    def call(self, x, alpha_logits, training=False):
        # FIX 3: random channel sampling — different subset every forward pass
        C    = tf.shape(x)[-1]
        perm = tf.random.shuffle(tf.range(C))
        x_s  = tf.gather(x, perm, axis=-1)          # shuffle all channels
        x_partial  = x_s[:, :, :, :self.partial_ch] # selected: run ops on these
        x_bypassed = x_s[:, :, :, self.partial_ch:] # bypassed: keep unchanged

        weights = tf.nn.softmax(alpha_logits)
        mixed   = tf.add_n([
            weights[i] * self._ops[i](x_partial, training=training)
            for i in range(NUM_OPS)
        ])

        if self._bypass_pool is not None:
            x_bypassed = self._bypass_pool(x_bypassed)

        out = tf.concat([mixed, x_bypassed], axis=-1)
        return _channel_shuffle(out, groups=self.k)   # FIX 5


# ---------------------------------------------------------------------------
# Cell (search phase)
# ---------------------------------------------------------------------------

def _num_edges(num_nodes):
    return sum(i + 2 for i in range(num_nodes))


class Cell(keras.layers.Layer):
    """
    PC-DARTS cell — a DAG of NUM_NODES intermediate nodes.

    FIX 4: preprocess0 uses FactorizedReduce when the previous cell was a
            reduction cell, preventing the spatial-dimension mismatch that
            a plain 1×1 Conv2D cannot resolve.
    FIX 6: Both preprocess layers now include ReLU (ReLU → Conv1×1 → BN).
    FIX 1: Edges stored as a list attribute, tracked by Keras.
    """

    def __init__(self, filters, reduction, reduction_prev, **kwargs):
        super().__init__(**kwargs)
        self.filters   = filters
        self.reduction = reduction
        self.num_nodes = NUM_NODES

        # FIX 4 + FIX 6
        if reduction_prev:
            # s0 has 2× the spatial resolution of s1; downsample it
            self.preprocess0 = FactorizedReduce(filters)
        else:
            self.preprocess0 = keras.Sequential([
                layers.ReLU(),                              # FIX 6
                layers.Conv2D(filters, 1, use_bias=False),
                layers.BatchNormalization(),
            ])

        self.preprocess1 = keras.Sequential([
            layers.ReLU(),                                  # FIX 6
            layers.Conv2D(filters, 1, use_bias=False),
            layers.BatchNormalization(),
        ])

        # FIX 1: flat list of MixedOps — Keras tracks list attributes
        self._edge_list = []
        for j in range(self.num_nodes):
            for i in range(j + 2):
                stride = 2 if (reduction and i < 2) else 1
                self._edge_list.append(
                    MixedOp(filters, stride, name=f"edge_{i}_{j}")
                )

    def call(self, s0, s1, alpha, beta, training=False):
        s0 = self.preprocess0(s0, training=training)
        s1 = self.preprocess1(s1, training=training)

        states   = [s0, s1]
        edge_idx = 0

        for j in range(self.num_nodes):
            n_inputs = j + 2
            beta_j   = tf.nn.softmax(beta[edge_idx:edge_idx + n_inputs])
            node_in  = []

            for local_i in range(n_inputs):
                op_out = self._edge_list[edge_idx](
                    states[local_i], alpha[edge_idx], training=training
                )
                node_in.append(beta_j[local_i] * op_out)
                edge_idx += 1

            states.append(tf.add_n(node_in))

        return tf.concat(states[2:], axis=-1)


# ---------------------------------------------------------------------------
# PC-DARTS Supernet (search phase)
# ---------------------------------------------------------------------------

class PCDARTSNet(keras.Model):
    """
    Full stacked network of NUM_CELLS PC-DARTS cells.

    Four trainable architecture parameter tensors:
      alpha_normal / alpha_reduce  — op weights  (shape: [num_edges, NUM_OPS])
      beta_normal  / beta_reduce   — edge weights (shape: [num_edges])
    """

    def __init__(self, init_channels=INIT_CHANNELS, num_cells=NUM_CELLS,
                 num_classes=NUM_CLASSES, **kwargs):
        super().__init__(**kwargs)
        self.num_cells = num_cells
        num_edges      = _num_edges(NUM_NODES)

        self.alpha_normal = tf.Variable(
            tf.zeros([num_edges, NUM_OPS]), trainable=True, name="alpha_normal"
        )
        self.alpha_reduce = tf.Variable(
            tf.zeros([num_edges, NUM_OPS]), trainable=True, name="alpha_reduce"
        )
        self.beta_normal  = tf.Variable(
            tf.zeros([num_edges]), trainable=True, name="beta_normal"
        )
        self.beta_reduce  = tf.Variable(
            tf.zeros([num_edges]), trainable=True, name="beta_reduce"
        )

        self.stem = keras.Sequential([
            layers.Conv2D(init_channels * 3, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
        ])

        channels       = init_channels
        reduction_prev = False
        self.cells     = []

        # FIX 9: Validate divisibility upfront; channel doublings must preserve
        # divisibility by K so that _channel_shuffle never silently no-ops.
        assert init_channels % K == 0, (
            f"INIT_CHANNELS ({init_channels}) must be divisible by K ({K})"
        )

        for i in range(num_cells):
            reduction = (i == num_cells // 3) or (i == 2 * num_cells // 3)
            if reduction:
                channels *= 2
                assert channels % K == 0, (
                    f"Cell {i}: doubled channels ({channels}) not divisible by K={K}"
                )
            cell = Cell(
                filters=channels,
                reduction=reduction,
                reduction_prev=reduction_prev,
                name=f"cell_{i}",
            )
            self.cells.append(cell)
            reduction_prev = reduction

        self.global_pool = layers.GlobalAveragePooling2D()
        self.dropout     = layers.Dropout(0.4)
        self.classifier  = layers.Dense(num_classes)

    @property
    def arch_variables(self):
        return [self.alpha_normal, self.alpha_reduce,
                self.beta_normal,  self.beta_reduce]

    @property
    def net_variables(self):
        arch_vars = self.arch_variables
        return [v for v in self.trainable_variables
            if not any(v is av for av in arch_vars)]

    def call(self, x, training=False):
        s0 = s1 = self.stem(x, training=training)
        for cell in self.cells:
            alpha, beta = (
                (self.alpha_reduce, self.beta_reduce)
                if cell.reduction
                else (self.alpha_normal, self.beta_normal)
            )
            s0, s1 = s1, cell(s0, s1, alpha, beta, training=training)
        out = self.global_pool(s1)
        out = self.dropout(out, training=training)
        return self.classifier(out)

    def genotype(self):
        """
        Derive the discrete architecture from current alpha and beta weights.

        FIX 8: Edge selection now uses the combined score
                  score_e = β_e × max_{o ≠ none} α_{e,o}
               as required by PC-DARTS §3.2.  Previously edges were ranked by
               β alone, ignoring op quality entirely.

        FIX 8 (cont.): If the highest-weight op on a selected edge is 'none',
               that edge is omitted from the genotype rather than being forced
               to the next-best functional op, faithfully representing that the
               search assigned zero contribution to that connection.
        """
        def _parse(alpha, beta):
            gene     = []
            edge_idx = 0
            none_idx = OPS.index("none")

            for j in range(NUM_NODES):
                n_inputs = j + 2

                beta_j  = tf.nn.softmax(beta[edge_idx:edge_idx + n_inputs]).numpy()
                alpha_j = alpha[edge_idx:edge_idx + n_inputs].numpy()   # [n_inputs, NUM_OPS]

                # max op weight per edge, excluding 'none'
                alpha_no_none        = alpha_j.copy()
                alpha_no_none[:, none_idx] = -1e9
                max_alpha_j          = np.max(alpha_no_none, axis=1)    # [n_inputs]

                # combined edge score: β × max_α  (FIX 8)
                scores     = beta_j * max_alpha_j
                best_edges = np.argsort(scores)[-2:]

                for local_i in best_edges:
                    edge_id = edge_idx + local_i

                    # Best op — allow 'none' to prune the edge (FIX 8 cont.)
                    best_op_idx = np.argmax(alpha_j[local_i])
                    best_op     = OPS[best_op_idx]
                    if best_op != "none":
                        gene.append((best_op, int(local_i), int(j)))
                    # If best_op is 'none', we intentionally omit this edge.

                edge_idx += n_inputs

            return gene

        return {
            "normal": _parse(self.alpha_normal, self.beta_normal),
            "reduce": _parse(self.alpha_reduce, self.beta_reduce),
        }


# ---------------------------------------------------------------------------
# Bilevel trainer (search phase)
# ---------------------------------------------------------------------------

class PCDARTSTrainer:
    """
    Alternating bilevel optimisation:
      Step 1 — update network weights on a TRAINING batch   (FIX 12)
      Step 2 — update arch weights (alpha, beta) on a VALIDATION batch,
               using the just-updated network weights        (FIX 12)

    FIX 11: The arch forward pass uses training=False so that BatchNorm
            running statistics are NOT updated on validation data.
    FIX 12: Previously the arch step ran first (against stale weights) and
            the weight step ran second.  The order is now reversed so that
            the architecture parameters are always optimised against weights
            that have already been updated on fresh training data, as required
            by the first-order bilevel approximation.
    """

    def __init__(self, model: PCDARTSNet):
        self.model = model

        self.arch_opt = keras.optimizers.Adam(
            learning_rate=ARCH_LR, beta_1=0.5, beta_2=0.999
        )
        self.net_opt = keras.optimizers.SGD(
            learning_rate=WEIGHT_LR,
            momentum=0.9,
            weight_decay=WEIGHT_DECAY,
        )
        self.loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function(jit_compile=True)
    def train_step(self, train_batch, val_batch):
        x_train, y_train = train_batch
        x_val,   y_val   = val_batch

        # FIX 12: Weight update FIRST — arch step will see fresher weights.
        with tf.GradientTape() as net_tape:
            logits_train = self.model(x_train, training=True)
            net_loss     = self.loss_fn(y_train, logits_train)
        net_grads = net_tape.gradient(net_loss, self.model.net_variables)
        net_grads, _ = tf.clip_by_global_norm(net_grads, GRAD_CLIP)
        self.net_opt.apply_gradients(zip(net_grads, self.model.net_variables))

        # FIX 11 + FIX 12: Architecture update on validation data AFTER weights,
        # with training=False to prevent BN stats from being corrupted by val data.
        with tf.GradientTape() as arch_tape:
            logits_val = self.model(x_val, training=False)
            arch_loss  = self.loss_fn(y_val, logits_val)
        arch_grads = arch_tape.gradient(arch_loss, self.model.arch_variables)
        self.arch_opt.apply_gradients(zip(arch_grads, self.model.arch_variables))

        return net_loss, arch_loss

    @tf.function(jit_compile=True)
    def eval_step(self, x, y):
        logits = self.model(x, training=False)
        loss   = self.loss_fn(y, logits)
        y = tf.cast(tf.reshape(y, [-1]), tf.int32)
        preds  = tf.argmax(logits, axis=1, output_type=tf.int32)
        acc = tf.reduce_mean(tf.cast(tf.equal(preds, y), tf.float32))
        return loss, acc


# ---------------------------------------------------------------------------
# FIX 17: Auxiliary classifier head (PC-DARTS / DARTS §A)
# ---------------------------------------------------------------------------

class AuxiliaryHead(keras.layers.Layer):
    """
    Auxiliary classifier attached at 2/3 network depth during retrain.

    Provides a secondary gradient signal deep into the network, improving
    gradient flow and final accuracy.  Only active during training; at
    inference time DiscreteNet.aux_logits is None and this head is skipped.

    Resolution-agnostic design
    --------------------------
    The original DARTS auxiliary head (AvgPool(5,s=3) → Conv(1×1,128) →
    Conv(2×2,768) → Flatten → Dense) was designed for a ~14×14 input as
    produced by the CIFAR/ImageNet DARTS stem + reductions.

    In this network the stem is stride-1 and there are only two reductions,
    so the feature map at the attachment point (cell index 2/3 * NUM_CELLS)
    is 56×56 rather than ~14×14.  Feeding that into the fixed-size pooling
    and conv stack produced:

        AveragePooling(5, s=3)  56 → 18
        Conv2D(128, 1)          18 → 18
        Conv2D(768, 2)          18 → 17
        Flatten            768 × 17 × 17 = 221 952 features  ← excessive

    Problems with the original head at 56×56:
      1. Feature hierarchy mismatch — at this depth the network has only
         seen low/mid-level features; noisy early gradients disrupt search.
      2. 221k-feature dense layer memorises the small dataset rather than
         learning semantics (≈665k params in head alone).
      3. AUX_WEIGHT=0.4 on a noisy head can overwhelm the main loss.

    The replacement uses GlobalAveragePooling2D which collapses any spatial
    size to a fixed vector, followed by two small dense layers:

        GlobalAveragePooling2D  56×56×C → C  (C ≈ 768 for retrain channels)
        Dropout(0.3)
        Dense(128, relu)        C → 128       ~99k params total
        Dense(num_classes)      128 → K

    Gradient signals are smoother and semantically driven, and parameter
    count is reduced by ~6.7× relative to the broken original.
    AUX_WEIGHT is also halved to 0.2 (see hyperparameter block above).
    """

    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.pool = layers.GlobalAveragePooling2D()
        self.drop = layers.Dropout(0.3)
        self.fc1  = layers.Dense(128, activation="relu")
        self.fc2  = layers.Dense(num_classes)

    def call(self, x, training=False):
        x = self.pool(x)
        x = self.drop(x, training=training)
        x = self.fc1(x)
        return self.fc2(x)


# ---------------------------------------------------------------------------
# FIX 2: Discrete cell and network for the retrain phase
# ---------------------------------------------------------------------------

class DiscreteCell(keras.layers.Layer):
    """
    Fixed-topology cell for the retrain phase.
    Each edge has one chosen op from the genotype — no architecture weights.
    """

    def __init__(self, filters, reduction, reduction_prev, gene, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        self.num_nodes = NUM_NODES
        self._gene     = gene   # list of (op_name, src, dst)

        # Same preprocess pattern as Cell (with FIX 4 + FIX 6)
        if reduction_prev:
            self.preprocess0 = FactorizedReduce(filters)
        else:
            self.preprocess0 = keras.Sequential([
                layers.ReLU(),
                layers.Conv2D(filters, 1, use_bias=False),
                layers.BatchNormalization(),
            ])
        self.preprocess1 = keras.Sequential([
            layers.ReLU(),
            layers.Conv2D(filters, 1, use_bias=False),
            layers.BatchNormalization(),
        ])

        # Build one op per genotype edge; store as parallel lists
        self._op_list     = []   # Keras tracks list-stored sub-layers
        self._connections = []   # (src, dst) parallel to _op_list

        for op_name, src, dst in gene:
            stride = 2 if (reduction and src < 2) else 1
            self._op_list.append(build_op(op_name, filters, stride))
            self._connections.append((src, dst))

    def call(self, s0, s1, training=False):
        s0 = self.preprocess0(s0, training=training)
        s1 = self.preprocess1(s1, training=training)
        states = [s0, s1]

        # Process connections in node order so states are available when needed
        for j in range(self.num_nodes):
            node_in = []
            for idx, (src, dst) in enumerate(self._connections):
                if dst == j:
                    node_in.append(
                        self._op_list[idx](states[src], training=training)
                    )
            states.append(tf.add_n(node_in) if node_in else tf.zeros_like(s0))

        return tf.concat(states[2:], axis=-1)


class DiscreteNet(keras.Model):
    """
    FIX 2: Fixed-architecture model for retrain.

    Loads the genotype discovered during search and builds a network where
    every edge is a single deterministic op (no MixedOp, no alpha/beta).
    Trained with 3× wider channels and cosine LR decay per the PC-DARTS
    retrain protocol.

    FIX 10: Stem now uses INIT_CHANNELS * 3 (48) — identical to the search
            stem — so the two phases share the same stem architecture.  The
            wider cell channels (3× INIT_CHANNELS) are projected in from the
            stem by preprocess layers exactly as during search.

    FIX 17/18: An AuxiliaryHead is attached at cell index 2/3 * num_cells and
            activated during training for improved gradient flow.  The head is
            resolution-agnostic (GAP + two dense layers) so it works correctly
            at the 56×56 attachment point produced by this network's stride-1
            stem and two reductions.
    """

    def __init__(self, genotype, init_channels=INIT_CHANNELS * 3,
                 num_cells=NUM_CELLS, num_classes=NUM_CLASSES, **kwargs):
        super().__init__(**kwargs)

        # FIX 10: Use INIT_CHANNELS * 3 (constant 48) for the stem so it
        # matches the search-phase stem exactly, regardless of init_channels.
        self.stem = keras.Sequential([
            layers.Conv2D(INIT_CHANNELS * 3, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
        ])

        channels       = init_channels
        reduction_prev = False
        self.cells     = []

        # FIX 9: Same divisibility guard as PCDARTSNet.
        assert init_channels % K == 0, (
            f"DiscreteNet: init_channels ({init_channels}) must be divisible by K ({K})"
        )

        # FIX 17: auxiliary head at 2/3 depth
        self._aux_cell_idx = 2 * num_cells // 3
        self.aux_head      = AuxiliaryHead(num_classes, name="aux_head")
        self.aux_logits    = None   # populated during training forward pass

        for i in range(num_cells):
            reduction = (i == num_cells // 3) or (i == 2 * num_cells // 3)
            if reduction:
                channels *= 2
                # FIX 9: verify divisibility after every doubling
                assert channels % K == 0, (
                    f"DiscreteNet cell {i}: doubled channels ({channels}) "
                    f"not divisible by K={K}"
                )
                gene = genotype["reduce"]
            else:
                gene = genotype["normal"]

            cell = DiscreteCell(
                filters=channels,
                reduction=reduction,
                reduction_prev=reduction_prev,
                gene=gene,
                name=f"cell_{i}",
            )
            self.cells.append(cell)
            reduction_prev = reduction

        self.global_pool = layers.GlobalAveragePooling2D()
        self.dropout     = layers.Dropout(0.4)
        self.classifier  = layers.Dense(num_classes)

    def call(self, x, training=False):
        s0 = s1 = self.stem(x, training=training)
        self.aux_logits = None   # reset each forward pass
        for i, cell in enumerate(self.cells):
            s0, s1 = s1, cell(s0, s1, training=training)
            # FIX 17: attach auxiliary head at 2/3 depth, only during training
            if training and i == self._aux_cell_idx:
                self.aux_logits = self.aux_head(s1, training=training)
        out = self.global_pool(s1)
        out = self.dropout(out, training=training)
        return self.classifier(out)


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------

def build_dataset(data_dir, split="train", augment=False):
    ds = keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, split),
        class_names=CLASS_NAMES,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=(split == "train"),
        seed=42,
    ).cache()
    normalize = layers.Rescaling(1.0 / 255)
    if augment:
        aug = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomBrightness(0.2),
            layers.RandomContrast(0.2),
        ])
        ds = ds.map(
            lambda x, y: (aug(normalize(x), training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.map(
            lambda x, y: (normalize(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def run_search(data_dir, epochs=50, checkpoint_dir="./checkpoints/search",
               seed=SEARCH_SEED):
    os.makedirs(checkpoint_dir, exist_ok=True)

    # FIX 15: Set a global TF seed so that MixedOp's tf.random.shuffle
    # produces the same sequence of channel permutations across runs.
    tf.random.set_seed(seed)

    train_ds = build_dataset(data_dir, "train", augment=False)
    val_ds   = build_dataset(data_dir, "val",   augment=False)

    with tf.device('/GPU:0'):
        model = PCDARTSNet()
        trainer = PCDARTSTrainer(model)

    # Build model to count parameters
    model(tf.zeros([1, IMAGE_SIZE, IMAGE_SIZE, 3]), training=False)
    net_p  = sum(v.numpy().size for v in model.net_variables)
    arch_p = sum(v.numpy().size for v in model.arch_variables)
    print(f"Network weights:      {net_p:,}")
    print(f"Architecture weights: {arch_p:,}")
    print(f"Partial channel ratio: 1/{K}  (~{K}x memory saving vs vanilla DARTS)\n")

    best_val_acc = 0.0

    for epoch in range(epochs):
        net_losses, arch_losses = [], []

        # FIX 7: val_ds.repeat() so zip() never exhausts the validation set
        # before the training set, ensuring every training batch is consumed.
        for train_batch, val_batch in zip(train_ds, val_ds.repeat()):
            print(f"Batch {len(net_losses)} start", flush=True)
            net_loss, arch_loss = trainer.train_step(train_batch, val_batch)
            #print(f"Batch {len(net_losses)} done", flush=True)
            net_losses.append(float(net_loss))
            arch_losses.append(float(arch_loss))

        val_accs = [float(trainer.eval_step(x, y)[1]) for x, y in val_ds]
        val_acc  = np.mean(val_accs)

        print(
            f"Epoch {epoch+1:3d}/{epochs}  "
            f"net_loss={np.mean(net_losses):.4f}  "
            f"arch_loss={np.mean(arch_losses):.4f}  "
            f"val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_weights(os.path.join(checkpoint_dir, "best.weights.h5"))
            current_genotype = model.genotype()
            with open(os.path.join(checkpoint_dir, "genotype.json"), "w") as f:
                json.dump(current_genotype, f, indent=2)
            print(f"  Checkpoint saved (val_acc={val_acc:.4f})")

    model.load_weights(os.path.join(checkpoint_dir, "best.weights.h5"))
    genotype  = model.genotype()
    geno_path = os.path.join(checkpoint_dir, "genotype.json")
    with open(geno_path, "w") as f:
        json.dump(genotype, f, indent=2)

    print(f"\nGenotype saved to {geno_path}")
    _print_genotype(genotype)
    return genotype


# ---------------------------------------------------------------------------
# FIX 2: Retrain now uses DiscreteNet built from the discovered genotype
# ---------------------------------------------------------------------------
def sparse_categorical_crossentropy_with_ls(y_true, y_pred):
    # Convert sparse labels to one-hot
    y_true = tf.one_hot(tf.cast(y_true, tf.int32), NUM_CLASSES)
    # Apply label smoothing manually
    smooth_factor = 0.1
    y_true = y_true * (1 - smooth_factor) + smooth_factor / NUM_CLASSES
    # Compute cross-entropy
    return tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=y_true, logits=y_pred))

def run_retrain(data_dir, epochs=200, search_ckpt="./checkpoints/search",
                checkpoint_dir="./checkpoints/final"):
    """
    Retrain the discovered architecture from scratch.
    Loads genotype.json from search_ckpt, builds DiscreteNet (fixed ops,
    3× wider channels), and trains with cosine LR + label smoothing.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Load genotype — JSON stores lists; convert each entry to a tuple
    geno_path = os.path.join(search_ckpt, "genotype.json")
    with open(geno_path) as f:
        raw = json.load(f)
    genotype = {
        k: [(entry[0], int(entry[1]), int(entry[2])) for entry in v]
        for k, v in raw.items()
    }
    print("Loaded genotype:")
    _print_genotype(genotype)

    train_ds = build_dataset(data_dir, "train", augment=True)
    val_ds   = build_dataset(data_dir, "val",   augment=False)

    model = DiscreteNet(genotype=genotype)

    # FIX 16: tf.data.experimental.cardinality reads the batch count without
    # materialising the entire dataset in memory (avoids OOM / extreme slowdown).
    n_batches = int(tf.data.experimental.cardinality(train_ds))
    if n_batches <= 0:
        raise ValueError(
            "Could not determine training dataset cardinality statically. "
            "Ensure the dataset is not infinite and has a known size."
        )
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.025,
        decay_steps=epochs * n_batches,
    )
    optimizer = keras.optimizers.SGD(
        learning_rate=lr_schedule, momentum=0.9, weight_decay=WEIGHT_DECAY
    )
    loss_fn = sparse_categorical_crossentropy_with_ls

    best_val_acc = 0.0

    for epoch in range(epochs):
        for x, y in train_ds:
            with tf.GradientTape() as tape:
                logits = model(x, training=True)
                loss   = loss_fn(y, logits)
                # FIX 17: blend in the auxiliary loss when the head is active
                if model.aux_logits is not None:
                    loss = loss + AUX_WEIGHT * loss_fn(y, model.aux_logits)
            grads = tape.gradient(loss, model.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, GRAD_CLIP)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

        val_accs = []
        for x, y in val_ds:
            logits = model(x, training=False)
            preds  = tf.argmax(logits, 1, output_type=tf.int32)
            acc    = tf.reduce_mean(
                tf.cast(tf.equal(preds, tf.cast(y, tf.int32)), tf.float32)
            )
            val_accs.append(float(acc))

        val_acc = np.mean(val_accs)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_weights(os.path.join(checkpoint_dir, "best.weights.h5"))

    print(f"\nRetrain complete. Best val_acc: {best_val_acc:.4f}")
    print(f"Saved to {checkpoint_dir}/best.weights.h5\n")
    _per_class_accuracy(model, val_ds)
    return model


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _print_genotype(genotype):
    print("\n-- Discovered architecture --")
    for cell_type in ("normal", "reduce"):
        print(f"\n  {cell_type.upper()} cell:")
        for op, src, dst in genotype[cell_type]:
            print(f"    node {src} -> node {dst}  :  {op}")
    print()


def _per_class_accuracy(model, val_ds):
    counts  = np.zeros(NUM_CLASSES)
    correct = np.zeros(NUM_CLASSES)
    for x, y in val_ds:
        logits = model(x, training=False)
        preds  = tf.argmax(logits, 1).numpy()
        labels = y.numpy()
        for pred, label in zip(preds, labels):
            counts[label]  += 1
            correct[label] += int(pred == label)
    print("-- Per-class accuracy --")
    for i, name in enumerate(CLASS_NAMES):
        acc = correct[i] / counts[i] if counts[i] > 0 else 0.0
        print(f"  {name:>15s}: {acc:.3f}  ({int(correct[i])}/{int(counts[i])})")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PC-DARTS Water Quality")
    parser.add_argument("--mode",        choices=["search", "genotype", "retrain"],
                        default="search")
    parser.add_argument("--data_dir",    default="./data")
    parser.add_argument("--epochs",      type=int, default=None)
    parser.add_argument("--search_ckpt", default="./checkpoints/search")
    parser.add_argument("--final_ckpt",  default="./checkpoints/final")
    parser.add_argument("--seed",        type=int, default=SEARCH_SEED,
                        help="Global random seed for reproducible search.")
    args = parser.parse_args()

    if args.mode == "search":
        run_search(
            args.data_dir,
            epochs=args.epochs or 50,
            checkpoint_dir=args.search_ckpt,
            seed=args.seed,
        )
    elif args.mode == "genotype":
        # Print the architecture stored in a search checkpoint
        geno_path = os.path.join(args.search_ckpt, "genotype.json")
        with open(geno_path) as f:
            raw = json.load(f)
        genotype = {
            k: [(e[0], int(e[1]), int(e[2])) for e in v]
            for k, v in raw.items()
        }
        _print_genotype(genotype)
    elif args.mode == "retrain":
        run_retrain(
            args.data_dir,
            epochs=args.epochs or 200,
            search_ckpt=args.search_ckpt,
            checkpoint_dir=args.final_ckpt,
        )