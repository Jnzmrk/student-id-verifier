"""Local web UI. Run: python app.py, then open http://127.0.0.1:7860"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

import config  # noqa: E402
from verifier import verify  # noqa: E402


def run(front_file, back_file):
    # gr.File passes the original upload untouched, so EXIF metadata and JPEG
    # compression survive for the tampering checks (gr.Image would re-encode it).
    return verify(front_file, back_file)


# delete_cache: Gradio's temporary copies of uploads are purged every 2 minutes
# if older than 5. The app itself never writes images to disk.
with gr.Blocks(title="Student ID verification", delete_cache=(120, 300)) as demo:
    gr.Markdown(
        "## Student ID verification\n"
        f"Upload photos of both sides of the ID. Current academic year: **{config.CURRENT_ACADEMIC_YEAR}**. "
        "Photos are processed on this computer and are not stored."
    )
    with gr.Row():
        front = gr.File(label="Front of the ID (JPG, PNG, WebP or HEIC)", file_types=["image", ".heic", ".heif", ".avif", ".webp"], type="filepath")
        back = gr.File(label="Back of the ID (JPG, PNG, WebP or HEIC)", file_types=["image", ".heic", ".heif", ".avif", ".webp"], type="filepath")
    button = gr.Button("Verify ID", variant="primary")
    output = gr.JSON(label="Verification result")
    button.click(run, inputs=[front, back], outputs=output)
    gr.Markdown(
        "_The confidence score reflects how sure the system is about this assessment, not a guarantee "
        "that the ID is genuine. Enrollment can only be confirmed against registrar records._"
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)