import os
import re
import shutil
import uuid
import numpy as np

STORAGE_DIR = os.getenv(
    "LOCAL_STORAGE_DIR",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "storage/employee_faces"),
)


def ensure_storage_dir():
    os.makedirs(STORAGE_DIR, exist_ok=True)


def _embedding_path(image_path: str) -> str:
    base, _ = os.path.splitext(image_path)
    return base + ".npy"


def sanitize_filename(filename: str) -> str:
    safe = os.path.basename(filename)
    if not re.match(r"^emp_\d+_[a-f0-9]+\.(jpg|jpeg|png)$", safe, re.IGNORECASE):
        raise ValueError(f"Invalid filename: {safe}")
    return safe


def store_file_locally(source_path: str, employee_id: str) -> dict:
    ensure_storage_dir()
    ext = os.path.splitext(source_path)[1].lower()
    if not ext:
        ext = ".jpg"
    
    # Strip non-digits just in case string variations leak into registration filenames
    clean_id = "".join(filter(str.isdigit, str(employee_id)))
    if not clean_id:
        clean_id = str(employee_id)
        
    filename = f"emp_{clean_id}_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = os.path.join(STORAGE_DIR, filename)
    shutil.copy2(source_path, dest_path)
    return {"success": True, "filename": filename, "path": dest_path}


def store_embedding(image_path: str, embedding: list) -> dict:
    emb_path = _embedding_path(image_path)
    np.save(emb_path, np.array(embedding, dtype=np.float32))
    return {"success": True, "path": emb_path}


def load_embedding(image_path: str) -> dict:
    emb_path = _embedding_path(image_path)
    if not os.path.exists(emb_path):
        return {"success": False, "error": "Embedding not found"}
    try:
        emb = np.load(emb_path)
        return {"success": True, "embedding": emb.tolist()}
    except Exception as e:
        return {"success": False, "error": str(e)}


def delete_file_locally(filename: str) -> dict:
    filename = os.path.basename(filename)
    file_path = os.path.join(STORAGE_DIR, filename)
    deleted = False
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            deleted = True
        except OSError as e:
            return {"success": False, "error": str(e)}

    emb_path = _embedding_path(file_path)
    if os.path.exists(emb_path):
        try:
            os.remove(emb_path)
        except OSError:
            pass

    if not deleted:
        return {"success": False, "error": "File not found"}
    return {"success": True, "message": "File and embedding deleted successfully"}


def get_local_path(filename: str) -> str:
    return os.path.join(STORAGE_DIR, filename)


def delete_employee_cache(employee_id: str) -> dict:
    """
    Delete ALL cached face images and embeddings for an employee.
    Called when an employee re-registers their face to prevent stale
    .npy files from accumulating in the storage directory.
    """
    ensure_storage_dir()
    incoming_numeric_id = "".join(filter(str.isdigit, str(employee_id)))
    deleted_any = False

    for fname in list(os.listdir(STORAGE_DIR)):
        parts = fname.split("_")
        if len(parts) < 3:
            continue

        stored_file_id = parts[1]
        stored_numeric_id = "".join(filter(str.isdigit, stored_file_id))
        is_match = (stored_file_id == str(employee_id)) or \
                   (incoming_numeric_id and stored_numeric_id and int(stored_numeric_id) == int(incoming_numeric_id))

        if not is_match:
            continue

        full_path = os.path.join(STORAGE_DIR, fname)
        try:
            if os.path.isfile(full_path):
                os.remove(full_path)
                deleted_any = True
        except OSError:
            pass

        # Delete associated .npy embedding
        emb_path = _embedding_path(full_path)
        if os.path.exists(emb_path):
            try:
                os.remove(emb_path)
            except OSError:
                pass

    return {
        "success": True,
        "deleted": deleted_any,
        "message": f"Cache cleaned for employee {employee_id}",
    }


def find_employee_face(employee_id: str) -> dict:
    """
    Find the stored face image for an employee by employee ID.
    Looks for files matching emp_{employee_id}_*.jpg|jpeg|png.
    Robustly maps "EMP-0118", "0118", and "118" back to the stored numeric ID.
    """
    ensure_storage_dir()
    
    # Standardize incoming string payload down to raw numbers
    incoming_numeric_id = "".join(filter(str.isdigit, str(employee_id)))
    if incoming_numeric_id:
        target_id_int = int(incoming_numeric_id)
    else:
        target_id_int = None

    for fname in os.listdir(STORAGE_DIR):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
            
        parts = fname.split("_")
        if len(parts) >= 3:
            # Check the stored filename segment (e.g., '118' or '119')
            stored_file_id = parts[1]
            stored_numeric_id = "".join(filter(str.isdigit, stored_file_id))
            
            # Match directly, or evaluate numeric equivalence (e.g., "0118" == 118)
            is_match = (stored_file_id == str(employee_id)) or \
                       (target_id_int is not None and stored_numeric_id and int(stored_numeric_id) == target_id_int)
            
            if is_match:
                full_path = os.path.join(STORAGE_DIR, fname)
                emb_path = _embedding_path(full_path)
                return {
                    "success": True,
                    "path": full_path,
                    "filename": fname,
                    "embedding_path": emb_path if os.path.exists(emb_path) else None,
                }
                
    return {"success": False, "error": f"Stored face not found for employee {employee_id}"}
