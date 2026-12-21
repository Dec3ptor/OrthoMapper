# Models served with the app

## slimsam-77-uniform-sliced

Segment Anything (SlimSAM-77, uniform pruning) for AI Detect, as ONNX for Transformers.js.

- Source: [Xenova/slimsam-77-uniform](https://huggingface.co/Xenova/slimsam-77-uniform), the ONNX
  export of [nielsr/slimsam-77-uniform](https://huggingface.co/nielsr/slimsam-77-uniform)
  (SlimSAM by Zigeng Chen et al., from Meta's Segment Anything). Licence: Apache-2.0, a copy is in
  `LICENSE-APACHE-2.0.txt`.
- `onnx/prompt_encoder_mask_decoder.onnx`, `config.json` and `preprocessor_config.json` are
  unchanged copies.
- `onnx/vision_encoder.onnx` is **modified**: its four global-attention layers work through the
  query rows in 8 slices instead of all at once (`tools/chunk_sam_attention.py`). Each slice is
  the same maths as before, so the output is the same (checked: largest difference 0.0), but the
  picture step needs about 280 MB of working memory instead of about 1.7 GB, which a phone's
  browser tab cannot give.

Re-make it with:

    python3 tools/chunk_sam_attention.py vision_encoder.onnx models/slimsam-77-uniform-sliced/onnx/vision_encoder.onnx
