"""The catalog of methods: where to find each regularization method.

Entries 1 to 80 are the list the catalog started from, in nine groups
(``survey=True``; number 26 is not used).  Entries from 81 on were added
later (``survey=False``).  ``status`` says where each entry stands:

``implemented``
    Available in this library under ``api`` (relative to ``torchregularizer``).
``partial``
    Part of the method is available; ``note`` says which part.
``native``
    Use the implementation of PyTorch or torchvision named in ``api``; this
    library does not duplicate it.
``planned``
    Not included.

``checked`` is ``False`` for an entry that is listed by its reference alone.

The method cards (``docs/METHODS.md``) say for every implemented method what
it was written from and which details its source leaves open.

``torchregularizer.catalog()`` returns the list; ``docs/CATALOG.md`` is
generated from it, and a test makes sure every ``api`` it names exists.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

__all__ = ["Candidate", "catalog", "GROUPS", "SURVEY_SIZE"]

GROUPS = (
    "Classical stochastic regularization",
    "Adaptive stochastic regularization",
    "Structured stochastic regularization",
    "Transformer regularization",
    "Schedules of the regularization strength",
    "Weight and parameter regularization",
    "Loss and consistency regularization",
    "Data-level regularization",
    "Architecture-specific and optimization-based regularization",
)

SURVEY_SIZE = 80


@dataclass(frozen=True)
class Candidate:
    number: int
    name: str
    group: str
    status: str
    api: str = ""
    note: str = ""
    checked: bool = True
    survey: bool = True

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _c(number: int, name: str, group: int, status: str, api: str = "", note: str = "",
       checked: bool = True) -> Candidate:
    if status not in ("implemented", "partial", "native", "planned"):
        raise ValueError(status)
    return Candidate(number, name, GROUPS[group - 1], status, api, note, checked, number <= SURVEY_SIZE)


_CATALOG = (
    # ------------------------------------------------------------------ entries 1 to 80
    # 1. classical stochastic
    _c(1, "Dropout", 1, "implemented", "Dropout", "inverted scaling is torch.nn.functional.dropout"),
    _c(2, "DropConnect", 1, "implemented", "DropConnect",
       "mode='modern' (shared mask) and mode='original' (per-example masks, masked biases, sampling inference)"),
    _c(3, "Gaussian Dropout", 1, "implemented", "GaussianDropout"),
    _c(4, "Fast Dropout", 1, "implemented", "FastDropoutLinear",
       "the Gaussian approximation of Wang and Manning (ICML 2013): a layer that propagates a mean and a "
       "variance, with stochastic.fast_relu, fast_sigmoid and sample_gaussian; networks are built by hand "
       "from these layers (convert() leaves them alone)"),
    _c(5, "Spatial Dropout", 1, "implemented", "SpatialDropout", "torch.nn.functional.dropout1d/2d/3d"),
    _c(6, "Alpha Dropout", 1, "implemented", "AlphaDropout", "torch.nn.functional.alpha_dropout"),
    _c(7, "Feature Alpha Dropout", 1, "implemented", "FeatureAlphaDropout",
       "torch.nn.functional.feature_alpha_dropout"),
    _c(8, "Gaussian Weight Noise", 1, "implemented", "GaussianWeightNoise"),
    _c(9, "Gaussian Activation Noise", 1, "implemented", "GaussianActivationNoise"),
    _c(10, "Monte Carlo Dropout", 1, "implemented", "mc_predict",
       "mc_dropout, mc_samples, predictive_entropy, mutual_information"),
    # 2. adaptive stochastic
    _c(11, "Standout", 2, "partial", "Standout",
       "Ba and Frey, NeurIPS 2013: the weight-tied variant; the variant with a separately trained standout "
       "network is not included"),
    _c(12, "Variational Dropout", 2, "implemented", "GaussianVariationalDropout",
       "Gaussian noise on the activations with one alpha per layer or per unit (Kingma, Salimans, Welling, "
       "NeurIPS 2015, Sec. 3.2 and 3.4); noise per weight is VariationalDropout(kl='kingma')"),
    _c(13, "Sparse Variational Dropout", 2, "implemented", "VariationalDropout"),
    _c(14, "Concrete Dropout", 2, "implemented", "ConcreteDropout"),
    _c(15, "Targeted Dropout", 2, "implemented", "TargetedDropout",
       "Gomez et al., arXiv:1905.13678 (2019)"),
    _c(16, "Guided Dropout", 2, "implemented", "GuidedDropout",
       "several details are left open by the paper; see the method card"),
    _c(17, "Advanced Dropout", 2, "implemented", "AdvancedDropout",
       "the mask and its parameters as in the paper and the authors' code; no KL term, "
       "because the paper writes it only symbolically (Eq. 21) and the authors' code has none"),
    _c(18, "AutoDropout", 2, "planned", "",
       "Pham and Le, AAAI 2021, arXiv:2101.01761: an automated search over dropout patterns, not one pattern"),
    _c(19, "SoftDropConnect", 2, "implemented", "SoftDropConnect",
       "paper and authors' code define different masks; both are available"),
    _c(20, "Adaptive DropConnect", 2, "planned", "",
       "Hssayni, Joudar, Ettaouil, 'An adaptive Drop method for deep neural networks regularization', "
       "Knowledge-Based Systems 253, 109567 (2022)", checked=False),
    _c(21, "Beta-Bernoulli Dropout", 2, "implemented", "BetaBernoulliDropout",
       "Lee, Kim, Yoon, Lee, Yang, Hwang, arXiv:1805.10896; the input-dependent version of the paper "
       "(Eq. 20-25) is not included"),
    _c(22, "Dynamic DropConnect", 2, "implemented", "DynamicDropConnect",
       "Yang and Chen, PAKDD 2025, arXiv:2502.19948"),
    _c(23, "Adaptive Dropout for Super-Resolution", 2, "implemented", "LayerAdaptiveDropout",
       "Xu, Yu, Tan, Zou, Zhao, CVPR 2025, arXiv:2506.12738: the blend w x + (1 - w) dropout(x) with a fixed "
       "or a learned w; the annealing of w over training is left to the caller"),
    _c(24, "Spectral Adaptive Dropout", 2, "planned", "",
       "Huang, Chen, Zheng, Information 16(6), 475 (2025): a drop rate set from the spectrum of the gradients"),
    _c(25, "Adaptive Conditional Dropout", 2, "implemented", "schedulers.LossDrivenRate",
       "Aykac, Aldin, Baha aldin, Scientific Reports 16, 23992 (2026); the method is called CDDR there. It "
       "is a rule that sets the dropout rate from the change of the epoch loss, so it lives with the "
       "schedulers. With the paper's constants the rate can only lie between 0.345 and 0.411; see the "
       "method card"),
    # 3. structured stochastic
    _c(27, "Stochastic Depth", 3, "implemented", "StochasticDepth", "the same class as DropPath"),
    _c(28, "DropPath", 3, "implemented", "DropPath"),
    _c(29, "Shake-Shake", 3, "implemented", "ShakeShake", "Gastaldi, arXiv:1705.07485"),
    _c(30, "ShakeDrop", 3, "implemented", "ShakeDrop",
       "Yamada, Iwamura, Akiba, Kise, IEEE Access 7 (2019), arXiv:1802.02375"),
    _c(31, "DropBlock", 3, "implemented", "DropBlock2d"),
    _c(32, "MaxDropout", 3, "implemented", "MaxDropout",
       "Santos, Colombo, Roder, Papa, arXiv:2007.13723; the paper's algorithm and the authors' code differ, "
       "and both are available (see the method card)"),
    _c(33, "DropGraph", 3, "planned", "",
       "Xiang, Zhang, Song, Liu, Yuan, Cai, 'Partial Graph Reasoning for Neural Network Regularization', "
       "arXiv:2106.01805: replaces dropped feature vectors by the output of a learned graph network"),
    _c(34, "Adversarial Dropout", 3, "implemented", "AdversarialDropout",
       "Park, Park, Shin, Moon, arXiv:1707.03631"),
    _c(35, "Spectral Dropout", 3, "implemented", "SpectralDropout",
       "Khan, Hayat, Porikli, Neural Networks 110 (2019), arXiv:1711.08591"),
    _c(36, "Skipout", 3, "planned", "",
       "Moayed and Mansoori, IEEE Access 10:62391-62401 (2022): freezes a changing subset of layers during "
       "backpropagation"),
    # 4. transformer
    _c(37, "Attention Dropout", 4, "native", "torch.nn.MultiheadAttention",
       "its dropout argument; SelfAttention(attn_drop=...) in this library is a plain reference block"),
    _c(38, "LayerDrop", 4, "implemented", "LayerDrop"),
    _c(39, "DropAttention", 4, "implemented", "DropAttention",
       "Lin Zehui, Liu, Huang, Chen, Qiu, Huang, arXiv:1907.11065"),
    _c(40, "Scheduled DropHead", 4, "implemented", "DropHead", "with schedulers.VShapeSchedule"),
    _c(41, "PatchDropout", 4, "implemented", "PatchDropout"),
    _c(42, "DropKey", 4, "implemented", "DropKey"),
    _c(43, "Explicit Dropout", 4, "implemented", "ExplicitDropout",
       "Agrawal, Oleksiienko, Iosifidis, arXiv:2604.20505: the deterministic penalties that "
       "stand in for dropout in attention and feed-forward layers"),
    _c(44, "Optimized Layer Dropout", 4, "implemented", "residual_drop_path",
       "the layer dropout of 'Don't Drop Dropout' (Elhoushi et al., ICML 2026, PMLR 306): one mask per "
       "sequence shared by the attention and feed-forward branches (drop_path_mask), rates that grow with "
       "depth (schedulers.depth_profile) and fall over training (schedulers.LinearSchedule), and the compute "
       "budget (schedulers.compute_budget)"),
    # 5. schedules
    _c(45, "Curriculum Dropout", 5, "implemented", "schedulers.CurriculumSchedule"),
    _c(46, "Early Dropout", 5, "implemented", "schedulers.EarlySchedule"),
    _c(47, "Late Dropout", 5, "implemented", "schedulers.LateSchedule"),
    _c(48, "Early Stochastic Depth", 5, "implemented", "schedulers.EarlySchedule",
       "with schedulers.depth_profile as the per-layer scale of the scheduler"),
    _c(49, "Late Stochastic Depth", 5, "implemented", "schedulers.LateSchedule",
       "with schedulers.depth_profile as the per-layer scale of the scheduler"),
    _c(50, "Front-loaded Dropout", 5, "implemented", "schedulers.front_loaded_profile",
       "a profile over depth, not a schedule over training time"),
    # 6. weights
    _c(51, "L1 regularization", 6, "implemented", "penalties.l1"),
    _c(52, "L2 regularization", 6, "implemented", "penalties.l2"),
    _c(53, "Elastic Net", 6, "implemented", "penalties.elastic_net"),
    _c(54, "Weight Decay / AdamW", 6, "native", "torch.optim.AdamW",
       "penalties.decay_groups builds the parameter groups; decoupled decay is not the L2 penalty"),
    _c(55, "L0 regularization", 6, "implemented", "L0Gate"),
    _c(56, "Group Lasso", 6, "implemented", "penalties.group_lasso"),
    _c(57, "Spectral Normalization", 6, "native", "torch.nn.utils.parametrizations.spectral_norm",
       "a reparameterisation; the spectral norm as a penalty or as a projected constraint are entries 92 and "
       "93"),
    _c(58, "Orthogonal regularization", 6, "implemented", "penalties.orthogonal",
       "the soft orthogonality penalty; the forms of Bansal et al. and of BigGAN are entries 94 and 95"),
    _c(59, "Jacobian regularization", 6, "implemented", "penalties.JacobianRegularizer",
       "Hoffman, Roberts, Yaida, arXiv:1908.02729: random projections, or the exact norm"),
    _c(60, "Hessian penalty", 6, "implemented", "penalties.HessianPenalty",
       "Peebles, Peebles, Zhu, Efros, Torralba, ECCV 2020, arXiv:2008.10599"),
    _c(61, "Kernel-based regularization", 6, "partial", "penalties.RKHSLowerBound",
       "Bietti, Mialon, Chen, Mairal, ICML 2019, arXiv:1810.00363: the gradient and adversarial-perturbation "
       "lower bounds of the RKHS norm, and the spectral-norm constraint (entry 93); the penalties built on "
       "image deformations are not implemented"),
    # 7. losses
    _c(62, "Label Smoothing", 7, "native", "torch.nn.functional.cross_entropy",
       "its label_smoothing argument; losses.label_smoothing_loss is a thin wrapper"),
    _c(63, "Confidence Penalty", 7, "implemented", "losses.confidence_penalty",
       "losses.ConfidencePenalty is the module"),
    _c(64, "R-Drop", 7, "implemented", "losses.rdrop_loss", "losses.RDropLoss is the module"),
    _c(65, "Fraternal Dropout", 7, "implemented", "losses.FraternalDropout",
       "Zolna, Arpit, Suhubdy, Bengio, ICLR 2018, arXiv:1711.00066"),
    _c(66, "Virtual Adversarial Training", 7, "implemented", "losses.VATLoss",
       "Miyato, Maeda, Koyama, Ishii, arXiv:1704.03976; in single precision the paper's finite-difference "
       "step gives a noisy direction (see the method card)"),
    _c(67, "Mean Teacher", 7, "implemented", "losses.MeanTeacher",
       "Tarvainen and Valpola, NIPS 2017, arXiv:1703.01780"),
    _c(68, "VICReg", 7, "implemented", "losses.VICReg",
       "Bardes, Ponce, LeCun, ICLR 2022, arXiv:2105.04906; the conventions of the equations and of the "
       "authors' code are both available"),
    # 8. data
    _c(69, "Mixup", 8, "implemented", "data.Mixup",
       "on a mini-batch, with the pairing and the coefficient returned for the loss; "
       "torchvision.transforms.v2.MixUp is the alternative of torchvision"),
    _c(70, "CutMix", 8, "implemented", "data.CutMix",
       "torchvision.transforms.v2.CutMix is the alternative of torchvision"),
    _c(71, "Cutout", 8, "implemented", "data.Cutout", "DeVries and Taylor, arXiv:1708.04552"),
    _c(72, "Random Erasing", 8, "native", "torchvision.transforms.RandomErasing"),
    _c(73, "Manifold Mixup", 8, "implemented", "data.ManifoldMixup",
       "Verma et al., ICML 2019, arXiv:1806.05236; mixes at a layer drawn at random, through forward hooks"),
    _c(74, "AugMix", 8, "native", "torchvision.transforms.AugMix"),
    _c(75, "RandAugment", 8, "native", "torchvision.transforms.RandAugment"),
    _c(76, "AutoAugment", 8, "native", "torchvision.transforms.AutoAugment"),
    # 9. architecture-specific and optimization
    _c(77, "Zoneout", 9, "implemented", "recurrent.Zoneout", "Krueger et al., arXiv:1606.01305"),
    _c(78, "WeightDrop / Locked Dropout", 9, "implemented", "recurrent.WeightDrop",
       "WeightDrop on the hidden-to-hidden weights of nn.LSTM, nn.GRU and nn.RNN (Merity, Keskar, Socher, "
       "ICLR 2018); Locked Dropout is LockedDropout"),
    _c(79, "DropEdge", 9, "implemented", "graph.DropEdge",
       "Rong, Huang, Xu, Huang, arXiv:1907.10903; on an edge index, without a dependency on a graph library"),
    _c(80, "SAM", 9, "implemented", "optim.SAM", "Foret, Kleiner, Mobahi, Neyshabur, arXiv:2010.01412"),
    # ------------------------------------------------------------------ added later
    # 1. classical stochastic
    _c(81, "Mixout", 1, "implemented", "Mixout",
       "Lee, Cho, Kang, ICLR 2020, arXiv:1909.11299: mixes the weights with the pre-trained ones instead of "
       "with zero"),
    # 2. adaptive stochastic
    _c(82, "Information Dropout", 2, "implemented", "InformationDropout",
       "Achille and Soatto, arXiv:1611.01353: the case of rectified activations with a log-uniform prior"),
    _c(83, "Evolutional Dropout", 2, "implemented", "EvolutionalDropout",
       "Li, Gong, Yang, NIPS 2016, arXiv:1602.02220: multinomial sampling with probabilities from the second "
       "moments of the mini-batch"),
    _c(84, "Nested Dropout", 2, "implemented", "NestedDropout",
       "Rippel, Gelbart, Adams, ICML 2014, arXiv:1402.0915: keeps a prefix of the units"),
    # 3. structured stochastic
    _c(85, "Free gate", 2, "implemented", "FreeGate",
       "one free keep probability per connection, trained through a straight-through mask; a control for "
       "learned gates, not a published method"),
    _c(86, "Swapout", 3, "implemented", "Swapout", "Singh, Hoiem, Forsyth, arXiv:1605.06465"),
    _c(87, "ScheduledDropPath", 3, "implemented", "structured.scheduled_drop_path_rate",
       "Zoph et al., arXiv:1707.07012 (NASNet): the rate of DropPath as a function of the step and of the "
       "cell; the scaling with depth and the final rates come from the reference code, not from the paper"),
    # 6. weights
    _c(88, "Max-norm constraint", 6, "implemented", "penalties.MaxNorm",
       "Srivastava et al., JMLR 15 (2014), Sec. 5.1: a projection applied after the optimizer step"),
    _c(89, "L2-SP", 6, "implemented", "penalties.L2SP",
       "Li, Grandvalet, Davoine, ICML 2018, arXiv:1802.01483: decay towards the pre-trained weights, with "
       "the L1 and the Fisher-weighted forms"),
    _c(90, "Input gradient regularization", 6, "implemented", "penalties.InputGradientPenalty",
       "double backpropagation, as in Ross and Doshi-Velez, AAAI 2018, arXiv:1711.09404"),
    _c(91, "Parseval networks", 6, "partial", "penalties.Parseval",
       "Cisse et al., ICML 2017, arXiv:1704.08847: the orthonormality retraction of the weights and the "
       "simplex projection; the rescaled convolutions and the convex aggregation layers are parts of the "
       "architecture and are left to the model"),
    _c(92, "Spectral norm regularization", 6, "implemented", "penalties.SpectralNormPenalty",
       "Yoshida and Miyato, arXiv:1705.10941: the sum of squared spectral norms, by power iteration"),
    _c(93, "Spectral norm constraint", 6, "implemented", "penalties.SpectralProjection",
       "Bietti, Mialon, Chen, Mairal, ICML 2019, arXiv:1810.00363: projection of the singular values after "
       "the optimizer step"),
    _c(94, "Orthogonality regularizers (SO, DSO, MC, SRIP)", 6, "implemented", "penalties.OrthogonalityPenalty",
       "Bansal, Chen, Wang, NeurIPS 2018, arXiv:1810.09102"),
    _c(95, "Orthogonal regularization of BigGAN", 6, "implemented", "penalties.BigGANOrthogonality",
       "Brock, Donahue, Simonyan, ICLR 2019, arXiv:1809.11096 (Eq. 3): the off-diagonal form"),
    # 7. losses
    _c(96, "Pi-model", 7, "implemented", "losses.PiModel", "Laine and Aila, ICLR 2017, arXiv:1610.02242"),
    _c(97, "Temporal Ensembling", 7, "implemented", "losses.TemporalEnsemble",
       "Laine and Aila, ICLR 2017, arXiv:1610.02242"),
    _c(98, "Expectation-linear dropout", 7, "implemented", "losses.ExpectationLinear",
       "Ma, Gao, Hu, Yu, Deng, Hovy, ICLR 2017, arXiv:1609.08017"),
    _c(99, "R3F", 7, "implemented", "losses.R3F",
       "Aghajanyan et al., ICLR 2021, arXiv:2008.03156: consistency under noise on the input embeddings"),
    _c(100, "Multi-Sample Dropout", 7, "implemented", "losses.MultiSampleDropout", "Inoue, arXiv:1905.09788"),
    _c(101, "DeCov", 7, "implemented", "losses.DeCov",
       "Cogswell, Ahmed, Girshick, Zitnick, Batra, ICLR 2016, arXiv:1511.06068: a penalty on the covariances "
       "of hidden activations"),
    _c(102, "Flooding", 7, "implemented", "losses.Flooding",
       "Ishida, Yamane, Sakai, Niu, Sugiyama, ICML 2020, arXiv:2002.08709"),
    # 8. data
    _c(103, "Hide-and-Seek", 8, "implemented", "data.HideAndSeek", "Singh and Lee, ICCV 2017, arXiv:1704.04232"),
    _c(104, "Cutoff", 8, "implemented", "data.Cutoff",
       "Shen, Zheng, Shen, Qu, Chen, arXiv:2009.13818: token, feature and span cutoff on embeddings, with "
       "losses.cutoff_loss for the consistency objective"),
    _c(105, "GridMask", 8, "planned", "",
       "Chen, Liu, Zhao, Wang, Jia, arXiv:2001.04086: erases a regular grid of squares from the image"),
    # 9. architecture-specific and optimization
    _c(106, "Recurrent dropout without memory loss", 9, "implemented", "recurrent.RecurrentDropoutLSTMCell",
       "Semeniuta, Severyn, Barth, COLING 2016, arXiv:1603.05118; recurrent.RecurrentDropoutGRUCell is the "
       "GRU form"),
    _c(107, "Variational RNN dropout", 9, "implemented", "recurrent.VariationalRNN",
       "Gal and Ghahramani, NIPS 2016, arXiv:1512.05287: the same masks on inputs and states at every step"),
    _c(108, "Embedding dropout", 9, "implemented", "recurrent.EmbeddingDropout",
       "drops whole word types (Gal and Ghahramani, NIPS 2016; Merity, Keskar, Socher, ICLR 2018)"),
    _c(109, "Word dropout", 9, "implemented", "recurrent.WordDropout",
       "replaces input tokens (Bowman et al., CoNLL 2016); recurrent.dropped_mean is the averaging form of "
       "Iyyer et al., ACL 2015"),
    _c(110, "Activation regularization (AR and TAR)", 9, "implemented", "recurrent.ActivationRegularization",
       "Merity, McCann, Socher, arXiv:1708.01009"),
    _c(111, "DropNode", 9, "implemented", "graph.DropNode",
       "Feng et al., NeurIPS 2020, arXiv:2005.11079 (GRAND); graph.grand_consistency is its consistency loss"),
    _c(112, "DropMessage", 9, "implemented", "graph.DropMessage",
       "Fang, Xiao, Wang, Xu, Yang, Yang, AAAI 2023, arXiv:2204.10037"),
    _c(113, "DropGNN", 9, "implemented", "graph.DropGNN",
       "Papp, Martinkus, Faber, Wattenhofer, NeurIPS 2021, arXiv:2111.06283"),
    _c(114, "ASAM", 9, "implemented", "optim.SAM",
       "SAM(adaptive=True): Kwon, Kim, Park, Choi, ICML 2021, arXiv:2102.11600"),
    _c(115, "Friendly SAM", 9, "implemented", "optim.FriendlySAM",
       "Li, Zhou, He, Cheng, Huang, CVPR 2024, arXiv:2403.12350"),
    _c(116, "GSAM", 9, "implemented", "optim.GSAM",
       "Zhuang et al., ICLR 2022, arXiv:2203.08065; optim.gsam_rho is its schedule of the radius"),
    _c(117, "Gradient noise", 9, "implemented", "optim.GradientNoise",
       "Neelakantan et al., arXiv:1511.06807: annealed Gaussian noise on the gradients"),
    _c(118, "Early stopping", 9, "implemented", "optim.EarlyStopping",
       "patience on a validation metric, with the best state kept"),
    _c(119, "Early stopping criteria GL, PQ, UP", 9, "implemented", "optim.PrecheltStopping",
       "Prechelt, 'Early Stopping - but when?' (1998)"),
    _c(120, "Weight averaging (SWA, EMA)", 9, "native", "torch.optim.swa_utils.AveragedModel",
       "PyTorch provides both; losses.MeanTeacher keeps its own average of the student"),
)


def catalog(status: Optional[str] = None, group: Optional[str] = None,
            survey: Optional[bool] = None) -> List[Candidate]:
    """The catalog of methods, optionally filtered.

    Parameters
    ----------
    status:
        ``"implemented"``, ``"partial"``, ``"native"`` or ``"planned"``.
    group:
        A substring of the name of a group, without regard to case.
    survey:
        ``True`` for entries 1 to 80, the list the catalog started from,
        ``False`` for the methods added later, ``None`` (default) for both.
    """
    out = list(_CATALOG)
    if status is not None:
        out = [c for c in out if c.status == status]
    if group is not None:
        out = [c for c in out if group.lower() in c.group.lower()]
    if survey is not None:
        out = [c for c in out if c.survey == bool(survey)]
    return out
