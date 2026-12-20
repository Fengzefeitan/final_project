from pathlib import Path
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from .services import text_search, image_search

ROOT = Path(__file__).resolve().parents[2]


def index(request):
    text_results = None
    image_results = None

    if request.method == "POST":
        if "text_query" in request.POST:
            query = request.POST.get("text_query", "").strip()
            if query:
                text_results = text_search(query)

        if "image_file" in request.FILES:
            uploaded = request.FILES["image_file"]
            fs = FileSystemStorage(location=ROOT / "webapp" / "media")
            filename = fs.save(uploaded.name, uploaded)
            image_path = fs.path(filename)
            image_results = image_search(image_path)

    return render(request, "retrieval/index.html", {
        "text_results": text_results,
        "image_results": image_results,
    })