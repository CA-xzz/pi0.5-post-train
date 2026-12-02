"""Run on the deployment GPU: python -m unittest discover -s tests -p test_cuda_graph.py."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.policies.rtc.modeling_rtc import RTCProcessor
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    CUDA_AVAILABLE = False


@unittest.skipUnless(CUDA_AVAILABLE, "Requires CUDA PyTorch and LeRobot")
class CudaGraphTests(unittest.TestCase):
    def setUp(self):
        module_path = Path(__file__).resolve().parents[1] / "piper_pi05/cuda_graph.py"
        spec = importlib.util.spec_from_file_location("cuda_graph_under_test", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(image_features={"image": None}, rtc_config=None)
                self.weight = torch.nn.Parameter(torch.ones(1, device="cuda"), requires_grad=False)

            def predict_action_chunk(self, batch, *, noise, **kwargs):
                text = (batch[OBS_LANGUAGE_TOKENS] * batch[OBS_LANGUAGE_ATTENTION_MASK]).sum()
                if self.config.rtc_config is not None:
                    def denoise(x):
                        return x * 0.1 + batch["image"].sum() * self.weight + text
                    velocity = self.model.rtc_processor.denoise_step(
                        x_t=noise, prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
                        inference_delay=kwargs.get("inference_delay", 4), time=0.5,
                        original_denoise_step_partial=denoise,
                        execution_horizon=self.config.rtc_config.execution_horizon)
                    return noise - 0.1 * velocity
                return noise + batch["image"].sum() * self.weight + text

        self.policy = Policy().eval()
        self.runner = module.CudaGraphActionPredictor(self.policy)
        self.batch = {"image": torch.ones((1, 3, 2, 2), device="cuda"),
                      OBS_LANGUAGE_TOKENS: torch.tensor([[1, 2, 3]], device="cuda"),
                      OBS_LANGUAGE_ATTENTION_MASK: torch.tensor([[True, True, False]], device="cuda")}
        self.noise = torch.zeros((1, 2, 3), device="cuda")

    def test_refreshes_all_inputs_and_retained_outputs(self):
        first = self.runner(self.batch, noise=self.noise)
        original = first.clone()
        for key, replacement in (
            ("image", torch.zeros_like(self.batch["image"])),
            (OBS_LANGUAGE_TOKENS, torch.tensor([[4, 5, 6]], device="cuda")),
            (OBS_LANGUAGE_ATTENTION_MASK, torch.tensor([[False, False, True]], device="cuda")),
        ):
            self.batch[key] = replacement
            actual = self.runner(self.batch, noise=self.noise)
            torch.testing.assert_close(actual, self.policy.predict_action_chunk(self.batch, noise=self.noise))
        self.noise = torch.ones_like(self.noise)
        actual = self.runner(self.batch, noise=self.noise)
        torch.testing.assert_close(actual, self.policy.predict_action_chunk(self.batch, noise=self.noise))
        torch.testing.assert_close(first, original)

    def test_rejects_shape_change(self):
        self.runner(self.batch, noise=self.noise)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.runner(self.batch, noise=torch.zeros((1, 3, 3), device="cuda"))

    def test_rejects_cpu_input(self):
        self.batch["image"] = self.batch["image"].cpu()
        with self.assertRaisesRegex(ValueError, "CUDA tensor"):
            self.runner(self.batch, noise=self.noise)

    def test_rejects_debug_tracking(self):
        self.policy.config.rtc_config = RTCConfig(enabled=True, debug=True)
        with self.assertRaisesRegex(ValueError, "debug"):
            type(self.runner)(self.policy)

    def test_rtc_dynamic_prefix_and_delay(self):
        self._check_rtc_dynamic_prefix_and_delay(10)

    def test_rtc_blend_twenty_dynamic_prefix_and_delay(self):
        self._check_rtc_dynamic_prefix_and_delay(20)

    def _check_rtc_dynamic_prefix_and_delay(self, blend):
        self.policy.config.rtc_config = RTCConfig(enabled=True, execution_horizon=blend)
        original = RTCProcessor(self.policy.config.rtc_config)
        self.policy.model = SimpleNamespace(rtc_processor=original)
        runner = type(self.runner)(self.policy)
        with torch.no_grad():
            noise = torch.randn((1, 50, 32), device="cuda")
            for length, delay in ((None, 4), (45, 4), (43, 2), (7, 9), (1, 0), (50, 9), (None, 4)):
                prefix = None if length is None else torch.randn((length, 7), device="cuda")
                kwargs = dict(noise=noise, prev_chunk_left_over=prefix, inference_delay=delay)
                expected = self.policy.predict_action_chunk(self.batch, **kwargs)
                actual = runner(self.batch, **kwargs)
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                self.assertIs(self.policy.model.rtc_processor, original)


if __name__ == "__main__":
    unittest.main()
