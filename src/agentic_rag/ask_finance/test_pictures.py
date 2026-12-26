"""Pictures of a document must become image chunks. Uses a hand-made Docling document, so no Docling model is needed."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docling_core.types.doc import DoclingDocument, ImageRef
from docling_core.types.doc.labels import DocItemLabel
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from document_parser import MultiModalChunker


def test_picture_with_caption_becomes_an_image_chunk(tmp_path):
    document = DoclingDocument(name="report")
    caption = document.add_text(label=DocItemLabel.CAPTION, text="Revenue by year")
    document.add_picture(image=ImageRef.from_pil(Image.new("RGB", (40, 30), "white"), dpi=72), caption=caption)
    document.add_picture()  # no image kept: must be skipped
    source = tmp_path / "report.pdf"
    source.write_bytes(b"stand-in")

    chunker = MultiModalChunker()
    with patch.object(chunker, "parse_document", return_value=SimpleNamespace(document=document)):
        images = [c for c in chunker.process_document(str(source)) if c.content_type == "image"]

    assert len(images) == 1
    assert images[0].content["description"] == "Revenue by year"
    assert images[0].metadata["format"] == "png"
    assert tuple(images[0].metadata["size"]) == (40, 30)


def test_converter_is_asked_to_keep_pictures():
    from docling.datamodel.base_models import InputFormat
    options = MultiModalChunker().converter.format_to_options[InputFormat.PDF].pipeline_options
    assert options.generate_picture_images
