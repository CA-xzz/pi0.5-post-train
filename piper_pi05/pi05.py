"""LeRobot's official normalization with one joint-absolute training/deployment contract."""
from dataclasses import fields
import inspect
import numpy as np
from .control import vector7
from .validator import load_dataset


def policy_config(dataset, device='cpu'):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    inputs = {'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(7,))}
    for name in ('image', 'image2'):
        height, width, _ = dataset.features[f'observation.images.{name}']['shape']
        inputs[f'observation.images.{name}'] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width))
    kwargs = dict(input_features=inputs,
                  output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(7,))}, device=device)
    if 'use_relative_actions' in {f.name for f in fields(PI05Config)}:
        kwargs['use_relative_actions'] = False
    else:
        # 0.4.4 has no relative-action option and its official processor is absolute-only.
        import importlib.util
        spec = importlib.util.find_spec('lerobot.policies.pi05.processor_pi05')
        from pathlib import Path
        if spec is None or 'RelativeActionsProcessorStep' in Path(spec.origin).read_text():
            raise ValueError('Unrecognized pi05 action processor; verify absolute-action support')
    config = PI05Config(**kwargs)
    config.validate_features()
    return config


def check_interface(root):
    import torch
    from lerobot.processor import (NormalizerProcessorStep, UnnormalizerProcessorStep,
                                   PolicyProcessorPipeline, AddBatchDimensionProcessorStep)
    dataset, metadata = load_dataset(root)
    config = policy_config(dataset)
    features = {**config.input_features, **config.output_features}
    normalizer = NormalizerProcessorStep(features=features, norm_map=config.normalization_mapping, stats=dataset.meta.stats)
    unnormalizer = UnnormalizerProcessorStep(features=features, norm_map=config.normalization_mapping, stats=dataset.meta.stats)
    pre = PolicyProcessorPipeline([AddBatchDimensionProcessorStep(), normalizer])
    post = PolicyProcessorPipeline([unnormalizer])
    sample = dataset[0]
    normalized = pre(sample)
    restored = post(normalized)
    for key in ('observation.state', 'action'):
        if not torch.isfinite(normalized[key]).all():
            raise ValueError(f'Nonfinite normalized {key}')
        torch.testing.assert_close(restored[key].squeeze(0), sample[key], atol=1e-5, rtol=1e-5)
    return {'compatible': True, 'state_shape': [7], 'action_shape': [7],
            'images': ['observation.images.image', 'observation.images.image2'],
            'use_relative_actions': False,
            'native_relative_actions_option': 'use_relative_actions' in inspect.signature(type(config)).parameters,
            'normalization': {k: v.value for k, v in config.normalization_mapping.items()},
            'official_normalization_roundtrip': True}


def deployment_target(unnormalized_action):
    """Call after the trained checkpoint's official postprocessor, before safety checks."""
    target = vector7(np.asarray(unnormalized_action))
    return target.copy()
