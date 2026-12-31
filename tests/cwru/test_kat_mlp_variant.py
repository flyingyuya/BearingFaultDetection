import unittest

import torch
from timm.models import create_model

from models import kavisiontransformer
from models.kavisiontransformer import KATSharedModeFusion, StandardGELUMlp


class KATMLPVariantTests(unittest.TestCase):
    def test_registered_mlp_variant_keeps_kat_tiny_input_and_output_shapes(self):
        model = create_model(
            "kat_tiny_mlp_gelu_patch16_256x128",
            pretrained=False,
            in_chans=1,
            num_classes=10,
        )
        model.eval()

        self.assertEqual(len(model.blocks), 4)
        self.assertTrue(all(isinstance(block.mlp, StandardGELUMlp) for block in model.blocks))
        self.assertTrue(
            all(isinstance(block.mlp.act, torch.nn.GELU) for block in model.blocks)
        )
        with torch.inference_mode():
            logits = model(torch.zeros(1, 1, 256, 128))

        self.assertEqual(tuple(logits.shape), (1, 10))

    def test_shared_mode_fusion_encodes_channels_separately_then_concatenates(self):
        if not torch.cuda.is_available():
            self.skipTest("KAT rational activation requires CUDA.")
        model = create_model(
            "kat_tiny_swish_patch16_256x128_shared_fusion",
            pretrained=False,
            in_chans=2,
            num_classes=10,
        ).cuda().eval()

        self.assertIsInstance(model, KATSharedModeFusion)
        self.assertEqual(model.encoder.patch_embed.proj.in_channels, 1)
        self.assertEqual(model.fusion_head.in_features, 384)
        with torch.inference_mode():
            logits = model(torch.zeros(1, 2, 256, 128, device="cuda"))

        self.assertEqual(tuple(logits.shape), (1, 10))
        with self.assertRaisesRegex(ValueError, "mode channels"):
            model(torch.zeros(1, 1, 256, 128, device="cuda"))


if __name__ == "__main__":
    unittest.main()
