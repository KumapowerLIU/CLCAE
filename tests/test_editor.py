"""Optional end-to-end checks of the local editor with the released weights."""

import os

import numpy as np
import pytest
import torch
from PIL import Image

from clcae.cli import main


def test_editor_boots_with_lossless_previews():
    gr = pytest.importorskip("gradio")
    import app

    demo = app.build_demo()
    galleries = [widget for widget in demo.blocks.values() if isinstance(widget, gr.Gallery)]
    assert len(galleries) == 1 and galleries[0].format == "png"
    assert app._sample("ffhq", 1).width == app._sample("ffhq", 1).height
    assert app._sample("car", 0).size == (585, 439)


@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("CLCAE_TEST_EDITOR") != "1", reason="Set CLCAE_TEST_EDITOR=1 with a CUDA GPU"
)
@pytest.mark.parametrize(
    ("domain", "index", "attribute", "factor", "size"),
    [("ffhq", 1, "smile", 2, (1024, 1024)), ("car", 0, "color", -27, (512, 384))],
)
def test_editor_matches_cli(tmp_path, domain, index, attribute, factor, size):
    import app

    assert torch.cuda.is_available()
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        source = app._sample(domain, index)
        image = tmp_path / "source.png"
        source.save(image)
        main(
            [
                "edit",
                "--domain",
                domain,
                "--input",
                str(image),
                "--output",
                str(tmp_path),
                "--attribute",
                attribute,
                "--factor",
                str(factor),
            ]
        )
        base, result, cache = app._run(source, domain, attribute, factor, None)
        assert result.size == base.size == size
        for name, actual in (("inversion", base), (f"{attribute}_{factor:+d}", result)):
            with Image.open(tmp_path / f"{name}.png") as expected:
                np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))
        assert app._run(source, domain, attribute, factor, cache)[2] is cache
        preview = app._preview(cache, domain, attribute, factor / 2)
        assert not np.array_equal(np.asarray(result), np.asarray(preview))
        for direction in app.DOMAINS[domain]:
            default = app._slider(domain, direction)["value"]
            assert app._preview(cache, domain, direction, default).size == size
