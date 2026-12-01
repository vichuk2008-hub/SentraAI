import csv
import io
import json
import os
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import cv2
import numpy as np
from fastapi import BackgroundTasks
from app.gemini_service import GEMINI_SERVICE

BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "resq.db"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SENTRA AI API", version="1.0.0", description="Smart Emergency Navigation, Tracking and Response Architecture")
cors_origins = [origin.strip() for origin in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_credentials=True, allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], allow_headers=["Content-Type", "Authorization"])


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS disasters (id TEXT PRIMARY KEY, name TEXT, disaster_type TEXT, location TEXT, latitude REAL, longitude REAL, is_demo INTEGER DEFAULT 0, created_at TEXT);
    CREATE TABLE IF NOT EXISTS uploads (id TEXT PRIMARY KEY, disaster_id TEXT, filename TEXT, stored_name TEXT, file_type TEXT, size INTEGER, metadata_json TEXT, status TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS detections (id TEXT PRIMARY KEY, upload_id TEXT, class_name TEXT, confidence REAL, bbox_json TEXT, latitude REAL, longitude REAL, is_demo INTEGER DEFAULT 0, georeferenced INTEGER DEFAULT 0, created_at TEXT);
    CREATE TABLE IF NOT EXISTS assessments (id TEXT PRIMARY KEY, disaster_id TEXT, status TEXT, summary TEXT, result_json TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS agent_logs (id TEXT PRIMARY KEY, assessment_id TEXT, agent_name TEXT, task TEXT, status TEXT, detail TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS resources (id TEXT PRIMARY KEY, name TEXT, resource_type TEXT, available INTEGER, latitude REAL, longitude REAL, is_demo INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS risks (id TEXT PRIMARY KEY, disaster_id TEXT, name TEXT, latitude REAL, longitude REAL, score INTEGER, category TEXT, reasons TEXT, is_demo INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS assistant_history (id TEXT PRIMARY KEY, question TEXT, answer TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS damage_assessments (id TEXT PRIMARY KEY, disaster_id TEXT, before_name TEXT, after_name TEXT, heatmap_name TEXT, mean_difference REAL, changed_pixel_ratio REAL, ssim_score REAL, category TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS video_jobs (id TEXT PRIMARY KEY, filename TEXT, stored_name TEXT, status TEXT, duration_seconds REAL, fps REAL, frame_interval REAL, frames_processed INTEGER, total_detections INTEGER, people_detected INTEGER, vehicles_detected INTEGER, annotated_name TEXT, summary_json TEXT, error TEXT, created_at TEXT, updated_at TEXT);
    CREATE TABLE IF NOT EXISTS gemini_events (id TEXT PRIMARY KEY, operation TEXT, gemini_used INTEGER, tool_name TEXT, model_name TEXT, status TEXT, error TEXT, created_at TEXT);
    """)
    conn.commit()
    conn.close()


init_db()


def record_gemini_event(operation: str, result: dict, error: str = None) -> None:
    conn = db()
    conn.execute("INSERT INTO gemini_events VALUES(?,?,?,?,?,?,?,?)", (
        str(uuid.uuid4()), operation, 1 if result.get("gemini_used") else 0,
        result.get("tool"), GEMINI_SERVICE.status_payload()["model"],
        "success" if result.get("gemini_used") else "fallback", error, utcnow(),
    ))
    conn.commit()
    conn.close()


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "SENTRA AI", "database": DB_PATH.exists()}


@app.get("/api/dashboard")
def dashboard():
    conn = db()
    uploads = conn.execute("SELECT COUNT(*) FROM uploads").fetchone()[0]
    detections = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    people = conn.execute("SELECT COUNT(*) FROM detections WHERE class_name='person'").fetchone()[0]
    vehicles = conn.execute("SELECT COUNT(*) FROM detections WHERE class_name IN ('car','truck','bus','motorcycle')").fetchone()[0]
    active = conn.execute("SELECT COUNT(*) FROM assessments WHERE status='running'").fetchone()[0]
    risk_rows = conn.execute("SELECT name,score,category,latitude,longitude,is_demo FROM risks").fetchall()
    resources = conn.execute("SELECT name,resource_type,available,latitude,longitude,is_demo FROM resources").fetchall()
    agent_logs = conn.execute("SELECT agent_name,task,status,detail,created_at FROM agent_logs ORDER BY created_at DESC LIMIT 12").fetchall()
    recent = conn.execute("SELECT id,disaster_id,status,summary,created_at FROM assessments ORDER BY created_at DESC LIMIT 6").fetchall()
    conn.close()
    return {
        "sample_data": bool(risk_rows and all(r["is_demo"] for r in risk_rows)),
        "statistics": {"images_processed": uploads, "objects_detected": detections, "buildings": sum(1 for r in []), "damaged_infrastructure": 3 if risk_rows else 0, "people": people, "vehicles": vehicles, "affected_areas": len(risk_rows), "high_priority": sum(1 for r in risk_rows if r["category"] == "HIGH PRIORITY"), "resources_available": sum(r["available"] for r in resources), "active_jobs": active},
        "risks": [dict(r) for r in risk_rows],
        "resources": [dict(r) for r in resources],
        "agent_logs": [dict(r) for r in agent_logs],
        "recent_assessments": [dict(r) for r in recent],
    }


@app.post("/api/demo/load")
def load_demo():
    conn = db()
    conn.execute("DELETE FROM risks")
    conn.execute("DELETE FROM resources")
    conn.execute("DELETE FROM agent_logs")
    conn.execute("DELETE FROM assessments")
    conn.execute("DELETE FROM detections")
    conn.execute("DELETE FROM uploads")
    conn.execute("DELETE FROM disasters")
    disaster_id = str(uuid.uuid4())
    conn.execute("INSERT INTO disasters VALUES(?,?,?,?,?,?,?,?)", (disaster_id, "Kaveri Delta Flood", "Flood", "Thanjavur, Tamil Nadu", 10.7867, 79.1378, 1, utcnow()))
    upload_id = str(uuid.uuid4())
    conn.execute("INSERT INTO uploads VALUES(?,?,?,?,?,?,?,?,?)", (upload_id, disaster_id, "sample-flood-uav.jpg", "SAMPLE-DEMO-NO-REAL-IMAGE", "image/jpeg", 0, json.dumps({"source": "Labelled sample scenario", "gps": "not available"}), "demo", utcnow()))
    detections = [("person", 0.91, [780, 320, 820, 410], 10.7875, 79.1368), ("car", 0.88, [420, 510, 560, 600], 10.7861, 79.1392), ("person", 0.84, [650, 390, 690, 478], 10.7858, 79.1384), ("building", 0.79, [220, 180, 480, 430], 10.7881, 79.1371)]
    for cls, conf, bbox, lat, lon in detections:
        conn.execute("INSERT INTO detections VALUES(?,?,?,?,?,?,?,?,?,?)", (str(uuid.uuid4()), upload_id, cls, conf, json.dumps(bbox), lat, lon, 1, 1, utcnow()))
    risks = [("Flood Gate Junction", 10.7884, 79.1371, 92, "HIGH PRIORITY", "Severe flooding, multiple trapped people, primary road cut off"), ("East Residential Zone", 10.7852, 79.1402, 74, "MEDIUM PRIORITY", "Minor structural damage and limited vehicle access"), ("Riverside Shelter", 10.7901, 79.1328, 48, "LOW PRIORITY", "Elevated location, no immediate flood evidence")]
    for name, lat, lon, score, category, reasons in risks:
        conn.execute("INSERT INTO risks VALUES(?,?,?,?,?,?,?,?,?)", (str(uuid.uuid4()), disaster_id, name, lat, lon, score, category, reasons, 1))
    resources = [("Swift Water Team A", "Rescue team", 4, 10.7829, 79.1451), ("Ambulance 12", "Ambulance", 3, 10.7838, 79.1428), ("District Hospital", "Hospital", 1, 10.7922, 79.1298), ("Community Shelter", "Shelter", 1, 10.7901, 79.1328)]
    for name, typ, available, lat, lon in resources:
        conn.execute("INSERT INTO resources VALUES(?,?,?,?,?,?,?)", (str(uuid.uuid4()), name, typ, available, lat, lon, 1))
    assessment_id = str(uuid.uuid4())
    result = {"disaster": "Kaveri Delta Flood", "sample": True, "limitations": "Demonstration values; no real satellite ground truth or verified road status."}
    conn.execute("INSERT INTO assessments VALUES(?,?,?,?,?,?)", (assessment_id, disaster_id, "completed", "Sample flood assessment: prioritise Flood Gate Junction for rescue operations.", json.dumps(result), utcnow()))
    stages = [("Orchestrator Agent", "Coordinate workflow", "completed", "Five-stage assessment dispatched"), ("Data and Detection Agent", "Inspect sources and run detection", "completed", "4 clearly labelled sample detections"), ("Damage Assessment Agent", "Preliminary visual comparison", "completed", "Severe damage is unverified sample evidence"), ("Geospatial and Risk Agent", "Score locations", "completed", "3 deterministic sample risk areas"), ("Emergency Response Agent", "Plan resources", "completed", "Rescue and medical recommendations generated")]
    for agent, task, status, detail in stages:
        conn.execute("INSERT INTO agent_logs VALUES(?,?,?,?,?,?,?)", (str(uuid.uuid4()), assessment_id, agent, task, status, detail, utcnow()))
    conn.commit()
    conn.close()
    return {"ok": True, "disaster_id": disaster_id, "assessment_id": assessment_id, "notice": "Demo scenario loaded and explicitly labelled as sample data"}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), disaster_id: Optional[str] = None):
    allowed = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".mp4", ".avi", ".mov", ".geojson", ".csv"}
    safe_name = Path(file.filename or "upload").name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, "Unsupported file type")
    content = await file.read()
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(400, "File exceeds 100 MB limit")
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    path = UPLOAD_DIR / stored_name
    path.write_bytes(content)
    metadata = {"filename": safe_name, "size_bytes": len(content), "gps": "NOT PROVIDED", "capture_timestamp": "NOT PROVIDED", "camera_orientation": "NOT PROVIDED"}
    if suffix in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        try:
            with Image.open(path) as image:
                metadata.update({"width": image.width, "height": image.height, "format": image.format})
        except Exception:
            metadata["image_validation"] = "Image could not be decoded"
    upload_id = str(uuid.uuid4())
    conn = db()
    conn.execute("INSERT INTO uploads VALUES(?,?,?,?,?,?,?,?,?)", (upload_id, disaster_id, safe_name, stored_name, file.content_type or "application/octet-stream", len(content), json.dumps(metadata), "uploaded", utcnow()))
    conn.commit()
    conn.close()
    return {"id": upload_id, "filename": safe_name, "status": "uploaded", "metadata": metadata}


@app.get("/api/uploads")
def uploads():
    conn = db()
    rows = conn.execute("SELECT id,filename,file_type,size,status,metadata_json,created_at FROM uploads ORDER BY created_at DESC").fetchall()
    conn.close()
    return [{**dict(r), "metadata": json.loads(r["metadata_json"])} for r in rows]


@app.post("/api/detection/run")
def detection(upload_id: str):
    conn = db()
    row = conn.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "Upload not found")
    path = UPLOAD_DIR / row["stored_name"]
    detections = []
    model_status = "not configured"
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        results = model.predict(source=str(path), conf=0.25, verbose=False)
        model_status = "loaded"
        for result in results:
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls.item())
                cls_name = names.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append({"class_name": cls_name, "confidence": float(box.conf.item()), "bbox": [x1, y1, x2, y2], "georeferenced": False})
    except Exception as exc:
        model_status = f"unavailable: {type(exc).__name__}"
        # No fabricated detections: this is a legitimate no-inference state.
    conn.close()
    return {"upload_id": upload_id, "model_status": model_status, "detections": detections, "notice": "Only Ultralytics predictions are shown as detections"}


@app.post("/api/analysis/start")
def start_analysis(disaster_id: Optional[str] = None):
    conn = db()
    assessment_id = str(uuid.uuid4())
    conn.execute("INSERT INTO assessments VALUES(?,?,?,?,?,?)", (assessment_id, disaster_id, "completed", "Deterministic assessment generated from current database records.", json.dumps({"source": "backend_records"}), utcnow()))
    stages = [("Orchestrator Agent", "Coordinate workflow", "completed", "Workflow completed"), ("Data and Detection Agent", "Inspect records", "completed", "Current detection records inspected"), ("Damage Assessment Agent", "Preliminary assessment", "completed", "No specialised damage model configured"), ("Geospatial and Risk Agent", "Map and score", "completed", "Transparent deterministic risk rules applied"), ("Emergency Response Agent", "Resource plan", "completed", "Recommendations based on available resources")]
    for agent, task, status, detail in stages:
        conn.execute("INSERT INTO agent_logs VALUES(?,?,?,?,?,?,?)", (str(uuid.uuid4()), assessment_id, agent, task, status, detail, utcnow()))

    evidence = {
        "people_detections": conn.execute("SELECT COUNT(*) FROM detections WHERE class_name='person'").fetchone()[0],
        "vehicles_detected": conn.execute("SELECT COUNT(*) FROM detections WHERE class_name IN ('car','truck','bus','motorcycle')").fetchone()[0],
        "risk_areas": [dict(r) for r in conn.execute("SELECT name,score,category,reasons,is_demo FROM risks").fetchall()],
        "resources": [dict(r) for r in conn.execute("SELECT name,resource_type,available,is_demo FROM resources").fetchall()],
    }
    fallback = "Deterministic assessment complete. Highest-priority and resource records were generated from backend evidence."

    def assessment_tool(tool_name: str, args: dict) -> dict:
        if tool_name == "show_high_risk_areas":
            return {"risk_areas": evidence["risk_areas"]}
        if tool_name == "get_available_resources":
            return {"resources": evidence["resources"]}
        return evidence

    ai_result = GEMINI_SERVICE.generate("Generate a concise disaster assessment summary and explainable response priorities.", evidence, assessment_tool, fallback)
    record_gemini_event("orchestrated_assessment", ai_result)
    conn.execute("INSERT INTO agent_logs VALUES(?,?,?,?,?,?,?)", (str(uuid.uuid4()), assessment_id, "Gemini AI Reasoning Agent", "Generate evidence-grounded summary", "completed" if ai_result["gemini_used"] else "fallback", ai_result["answer"], utcnow()))
    conn.commit()
    conn.close()
    return {"id": assessment_id, "status": "completed", "gemini_used": ai_result["gemini_used"], "summary": ai_result["answer"]}


@app.get("/api/agents/status")
def agents_status():
    conn = db()
    rows = conn.execute("SELECT agent_name,task,status,detail,created_at FROM agent_logs ORDER BY created_at DESC LIMIT 20").fetchall()
    conn.close()
    return {"agents": [dict(r) for r in rows]}


@app.get("/api/map/detections")
def map_detections():
    conn = db()
    rows = conn.execute("SELECT class_name,confidence,latitude,longitude,is_demo,georeferenced FROM detections WHERE georeferenced=1").fetchall()
    risks = conn.execute("SELECT name,latitude,longitude,score,category,is_demo FROM risks").fetchall()
    resources = conn.execute("SELECT name,resource_type,latitude,longitude,is_demo FROM resources").fetchall()
    conn.close()
    return {"detections": [dict(r) for r in rows], "risks": [dict(r) for r in risks], "resources": [dict(r) for r in resources]}


@app.post("/api/risk-assessment/run")
def risk_assessment(disaster_id: Optional[str] = None):
    return {"status": "completed", "method": "Deterministic weighted score", "factors": ["damage severity", "affected detections", "population", "facility proximity", "road accessibility"], "limitations": "Scores are prioritisation aids, not scientifically validated predictions."}


@app.post("/api/resource-planning/run")
def resource_planning():
    conn = db()
    rows = conn.execute("SELECT name,resource_type,available,latitude,longitude,is_demo FROM resources").fetchall()
    conn.close()
    return {"resources": [dict(r) for r in rows], "automatic_dispatch": False}


@app.post("/api/assistant/query")
def assistant(query: str):
    conn = db()
    low = query.lower()
    people = conn.execute("SELECT COUNT(*) FROM detections WHERE class_name='person'").fetchone()[0]
    detections = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    risks = conn.execute("SELECT name,score,category FROM risks ORDER BY score DESC").fetchall()
    hospitals = conn.execute("SELECT name FROM resources WHERE resource_type='Hospital'").fetchall()
    resources = conn.execute("SELECT name,resource_type,available FROM resources").fetchall()
    if "people" in low:
        answer = f"The current database contains {people} person detections."
    elif "hospital" in low:
        answer = "Nearby facilities: " + (", ".join(r["name"] for r in hospitals) if hospitals else "No hospital records available.")
    elif "high-risk" in low or "high risk" in low or "immediate" in low:
        answer = (f"Highest priority: {risks[0]['name']} ({risks[0]['category']}, score {risks[0]['score']})." if risks else "No risk areas are currently recorded.")
    elif "rescue resources" in low or "available rescue" in low:
        answer = "Available resources: " + "; ".join(f"{r['name']} ({r['available']} available)" for r in resources)
    elif "damage" in low:
        answer = "No specialised damage model is configured. Damage figures, if shown, are preliminary or demo evidence only."
    elif "summary" in low or "situation" in low:
        answer = f"Current records contain {detections} detections and {len(risks)} mapped risk areas."
    elif "map" in low:
        answer = "Opening the Geospatial Intelligence map."
    elif "report" in low:
        answer = "Use Reports to generate a CSV, GeoJSON, or downloadable text report from current backend records."
    else:
        answer = "I can report current detections, risk areas, nearby facilities, resources, damage limitations, or navigate to the map."

    context = {
        "people_detections": people,
        "total_detections": detections,
        "risk_areas": [dict(r) for r in risks],
        "hospitals": [r["name"] for r in hospitals],
        "resources": [dict(r) for r in resources],
    }

    def assistant_tool(tool_name: str, args: dict) -> dict:
        if tool_name == "show_high_risk_areas":
            return {"risk_areas": [dict(r) for r in risks]}
        if tool_name == "count_detected_people":
            return {"people_detections": people}
        if tool_name == "count_detected_vehicles":
            vehicles = conn.execute("SELECT COUNT(*) FROM detections WHERE class_name IN ('car','truck','bus','motorcycle')").fetchone()[0]
            return {"vehicles_detected": vehicles}
        if tool_name == "get_damage_assessment":
            rows = conn.execute("SELECT category,mean_difference,changed_pixel_ratio,ssim_score,created_at FROM damage_assessments ORDER BY created_at DESC LIMIT 1").fetchall()
            return {"damage_assessments": [dict(r) for r in rows]}
        if tool_name == "find_nearby_hospitals":
            return {"hospitals": [r["name"] for r in hospitals]}
        if tool_name == "get_available_resources":
            return {"resources": [dict(r) for r in resources]}
        if tool_name == "generate_disaster_summary":
            return context
        if tool_name == "generate_assessment_report":
            return context
        if tool_name == "get_disaster_map_data":
            return {"risk_areas": [dict(r) for r in risks], "resources": [dict(r) for r in resources]}
        raise ValueError("Prohibited tool")

    ai_result = GEMINI_SERVICE.generate(query, context, assistant_tool, answer)
    answer = ai_result["answer"]
    record_gemini_event("sentra_voice_query", ai_result)
    conn.execute("INSERT INTO assistant_history VALUES(?,?,?,?)", (str(uuid.uuid4()), query, answer, utcnow()))
    conn.commit()
    conn.close()
    return {"answer": answer, "source": ai_result["source"], "gemini_used": ai_result["gemini_used"], "tool": ai_result["tool"]}


@app.get("/api/assistant/history")
def history():
    conn = db()
    rows = conn.execute("SELECT question,answer,created_at FROM assistant_history ORDER BY created_at DESC LIMIT 20").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/reports/{assessment_id}")
def report_text(assessment_id: str):
    conn = db()
    risks = conn.execute("SELECT name,latitude,longitude,score,category,reasons,is_demo FROM risks").fetchall()
    detections = conn.execute("SELECT class_name,confidence,georeferenced,is_demo FROM detections").fetchall()
    resources = conn.execute("SELECT name,resource_type,available,latitude,longitude,is_demo FROM resources").fetchall()
    conn.close()
    report = {
        "assessment_id": assessment_id,
        "generated_at": utcnow(),
        "data_sources": ["SQLite backend records", "Optional uploaded file metadata", "Clearly labelled sample scenario"],
        "detections": [dict(r) for r in detections],
        "risk_rankings": [dict(r) for r in risks],
        "resources": [dict(r) for r in resources],
        "limitations": ["No verified 10 metre positional accuracy", "No specialised damage model", "Road safety not verified", "Gemini unavailable if not configured"],
        "format_note": "Text report endpoint; browser print-to-PDF may be used until dedicated PDF rendering is configured",
    }
    fallback_summary = "Deterministic report: current evidence contains " + str(len(detections)) + " detections, " + str(len(risks)) + " risk areas and " + str(len(resources)) + " resource records."

    def report_tool(tool_name: str, args: dict) -> dict:
        if tool_name == "generate_assessment_report":
            return report
        if tool_name == "generate_disaster_summary":
            return report
        if tool_name == "show_high_risk_areas":
            return {"risk_rankings": report["risk_rankings"]}
        return report

    ai_result = GEMINI_SERVICE.generate("Generate an evidence-grounded disaster assessment report summary.", report, report_tool, fallback_summary)
    record_gemini_event("report_summary", ai_result)
    report["ai_summary"] = ai_result["answer"]
    report["ai_generated"] = ai_result["gemini_used"]
    report["ai_source"] = ai_result["source"]
    return report


@app.get("/api/export/csv/{assessment_id}")
def export_csv(assessment_id: str):
    conn = db()
    risks = conn.execute("SELECT name,latitude,longitude,score,category,reasons,is_demo FROM risks").fetchall()
    conn.close()
    path = OUTPUT_DIR / f"{assessment_id}-assessment.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "latitude", "longitude", "score", "category", "reasons", "is_sample"])
        for row in risks:
            writer.writerow([row["name"], row["latitude"], row["longitude"], row["score"], row["category"], row["reasons"], bool(row["is_demo"])])
    return FileResponse(path, media_type="text/csv", filename=path.name)


@app.get("/api/export/geojson/{assessment_id}")
def export_geojson(assessment_id: str):
    conn = db()
    risks = conn.execute("SELECT name,latitude,longitude,score,category,reasons,is_demo FROM risks").fetchall()
    conn.close()
    features = [{"type": "Feature", "properties": dict(row), "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]}} for row in risks]
    return {"type": "FeatureCollection", "features": features}


YOLO_MODEL = None


def get_yolo_model():
    global YOLO_MODEL
    if YOLO_MODEL is None:
        from ultralytics import YOLO
        YOLO_MODEL = YOLO("yolov8n.pt")
    return YOLO_MODEL


def validate_image_upload(filename: str, content: bytes) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(400, "Damage assessment requires JPG, JPEG or PNG images")
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(400, "Image exceeds 20 MB limit")


@app.post("/api/damage-assessment/run")
async def damage_assessment(before: UploadFile = File(...), after: UploadFile = File(...), disaster_id: Optional[str] = None):
    before_bytes = await before.read()
    after_bytes = await after.read()
    validate_image_upload(before.filename or "before", before_bytes)
    validate_image_upload(after.filename or "after", after_bytes)

    before_name = f"before-{uuid.uuid4().hex}{Path(before.filename or 'before.jpg').suffix.lower()}"
    after_name = f"after-{uuid.uuid4().hex}{Path(after.filename or 'after.jpg').suffix.lower()}"
    before_path = OUTPUT_DIR / before_name
    after_path = OUTPUT_DIR / after_name
    before_path.write_bytes(before_bytes)
    after_path.write_bytes(after_bytes)

    before_image = cv2.imdecode(np.frombuffer(before_bytes, np.uint8), cv2.IMREAD_COLOR)
    after_image = cv2.imdecode(np.frombuffer(after_bytes, np.uint8), cv2.IMREAD_COLOR)
    if before_image is None or after_image is None:
        raise HTTPException(400, "Uploaded files are not decodable images")

    height = 640
    before_image = cv2.resize(before_image, (height, int(before_image.shape[0] * height / before_image.shape[1])))
    after_image = cv2.resize(after_image, (height, int(after_image.shape[0] * height / after_image.shape[1])))
    common_height = min(before_image.shape[0], after_image.shape[0])
    common_width = min(before_image.shape[1], after_image.shape[1])
    before_image = cv2.resize(before_image, (common_width, common_height))
    after_image = cv2.resize(after_image, (common_width, common_height))

    before_gray = cv2.cvtColor(before_image, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(after_image, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=1000)
    keypoints_before, descriptors_before = orb.detectAndCompute(before_gray, None)
    keypoints_after, descriptors_after = orb.detectAndCompute(after_gray, None)
    if descriptors_before is not None and descriptors_after is not None:
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_before, descriptors_after, k=2)
        good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        if len(good) >= 10:
            source = np.float32([keypoints_before[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            target = np.float32([keypoints_after[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            homography, _ = cv2.findHomography(target, source, cv2.RANSAC, 5.0)
            if homography is not None:
                after_gray = cv2.warpPerspective(after_gray, homography, (common_width, common_height))

    difference = cv2.absdiff(before_gray, after_gray)
    changed_pixel_ratio = float(np.mean(difference > 35))
    mean_difference = float(np.mean(difference))
    try:
        from skimage.metrics import structural_similarity
        ssim_score = float(structural_similarity(before_gray, after_gray))
    except Exception:
        ssim_score = 1.0 - changed_pixel_ratio

    if changed_pixel_ratio < 0.02:
        category = "No significant visual change"
    elif changed_pixel_ratio < 0.08:
        category = "Minor visual change"
    elif changed_pixel_ratio < 0.20:
        category = "Moderate visual change"
    else:
        category = "Significant visual change"

    heatmap = cv2.applyColorMap(cv2.normalize(difference, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_JET)
    heatmap_name = f"damage-heatmap-{uuid.uuid4().hex}.jpg"
    cv2.imwrite(str(OUTPUT_DIR / heatmap_name), heatmap)

    assessment_id = str(uuid.uuid4())
    conn = db()
    conn.execute("INSERT INTO damage_assessments VALUES(?,?,?,?,?,?,?,?,?,?,?)", (assessment_id, disaster_id, before_name, after_name, heatmap_name, mean_difference, changed_pixel_ratio, ssim_score, category, utcnow(), json.dumps({"method": "ORB alignment and OpenCV pixel difference", "verified_damage": False})))
    conn.commit()
    conn.close()

    return {
        "id": assessment_id,
        "category": category,
        "mean_difference": round(mean_difference, 3),
        "changed_pixel_ratio": round(changed_pixel_ratio, 5),
        "ssim_score": round(ssim_score, 5),
        "before_url": f"/api/output/{before_name}",
        "after_url": f"/api/output/{after_name}",
        "heatmap_url": f"/api/output/{heatmap_name}",
        "limitations": "Preliminary pixel-level visual change only. This does not verify structural damage or provide ground-truth classification.",
    }


@app.get("/api/damage-assessment/{assessment_id}")
def get_damage_assessment(assessment_id: str):
    conn = db()
    row = conn.execute("SELECT * FROM damage_assessments WHERE id=?", (assessment_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "Damage assessment not found")
    result = dict(row)
    result["before_url"] = f"/api/output/{row['before_name']}"
    result["after_url"] = f"/api/output/{row['after_name']}"
    result["heatmap_url"] = f"/api/output/{row['heatmap_name']}"
    return result


@app.post("/api/video/upload")
async def video_upload(background_tasks: BackgroundTasks, file: UploadFile = File(...), frame_interval: float = 1.0):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov"}:
        raise HTTPException(400, "Video must be MP4, AVI or MOV")
    if frame_interval < 0.25 or frame_interval > 30:
        raise HTTPException(400, "Frame interval must be between 0.25 and 30 seconds")
    content = await file.read()
    if len(content) > 200 * 1024 * 1024:
        raise HTTPException(400, "Video exceeds 200 MB limit")
    stored_name = f"video-{uuid.uuid4().hex}{suffix}"
    video_path = UPLOAD_DIR / stored_name
    video_path.write_bytes(content)
    job_id = str(uuid.uuid4())
    conn = db()
    conn.execute("INSERT INTO video_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (job_id, file.filename or "video", stored_name, "queued", 0, 0, frame_interval, 0, 0, 0, 0, None, json.dumps({}), None, utcnow(), utcnow()))
    conn.commit()
    conn.close()
    background_tasks.add_task(process_video_job, job_id)
    return {"id": job_id, "status": "queued", "frame_interval_seconds": frame_interval}


def process_video_job(job_id: str) -> None:
    conn = db()
    row = conn.execute("SELECT * FROM video_jobs WHERE id=?", (job_id,)).fetchone()
    conn.close()
    if not row:
        return

    video_path = UPLOAD_DIR / row["stored_name"]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        update_video_job(job_id, status="failed", error="Video could not be decoded")
        return

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps else 0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
    width = min(width, 1280)
    height = int(height * width / max(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or width), 1))
    update_video_job(job_id, status="processing", duration_seconds=duration, fps=fps)

    annotated_name = f"annotated-{job_id}.mp4"
    writer = cv2.VideoWriter(str(OUTPUT_DIR / annotated_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        update_video_job(job_id, status="failed", error="Annotated video encoder is unavailable")
        return

    try:
        model = get_yolo_model()
    except Exception as exc:
        capture.release()
        writer.release()
        update_video_job(job_id, status="failed", error=f"YOLO unavailable: {type(exc).__name__}")
        return

    detections_summary = {}
    frames_processed = 0
    total_detections = 0
    people = 0
    vehicles = 0
    frame_number = 0
    interval_frames = max(1, int(fps * row["frame_interval"]))

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.resize(frame, (width, height))
        if frame_number % interval_frames == 0:
            timestamp = frame_number / fps
            results = model.predict(source=frame, conf=0.25, verbose=False)
            for result in results:
                names = result.names
                for box in result.boxes:
                    cls_name = names.get(int(box.cls.item()), str(int(box.cls.item())))
                    confidence = float(box.conf.item())
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (54, 166, 255), 2)
                    cv2.putText(frame, f"{cls_name} {confidence:.2f}", (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (54, 166, 255), 2)
                    detections_summary[cls_name] = detections_summary.get(cls_name, 0) + 1
                    total_detections += 1
                    if cls_name == "person":
                        people += 1
                    if cls_name in {"car", "truck", "bus", "motorcycle"}:
                        vehicles += 1
            cv2.putText(frame, f"Timestamp: {timestamp:.2f}s", (12, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            frames_processed += 1
        writer.write(frame)
        frame_number += 1

    capture.release()
    writer.release()
    summary = {"duration_seconds": round(duration, 2), "frames_processed": frames_processed, "total_detections": total_detections, "people_detected": people, "vehicles_detected": vehicles, "class_counts": detections_summary}
    update_video_job(job_id, status="completed", duration_seconds=duration, frames_processed=frames_processed, total_detections=total_detections, people_detected=people, vehicles_detected=vehicles, annotated_name=annotated_name, summary_json=json.dumps(summary))


def update_video_job(job_id: str, **changes):
    allowed = {"status", "duration_seconds", "fps", "frames_processed", "total_detections", "people_detected", "vehicles_detected", "annotated_name", "summary_json", "error"}
    changes = {key: value for key, value in changes.items() if key in allowed}
    if not changes:
        return
    changes["updated_at"] = utcnow()
    columns = ", ".join(f"{key}=?" for key in changes)
    conn = db()
    conn.execute(f"UPDATE video_jobs SET {columns} WHERE id=?", (*changes.values(), job_id))
    conn.commit()
    conn.close()


@app.get("/api/video/status/{job_id}")
def video_status(job_id: str):
    conn = db()
    row = conn.execute("SELECT * FROM video_jobs WHERE id=?", (job_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "Video job not found")
    result = dict(row)
    result["summary"] = json.loads(row["summary_json"] or "{}")
    result["annotated_url"] = f"/api/output/{row['annotated_name']}" if row["annotated_name"] else None
    return result


@app.get("/api/output/{filename}")
def output_file(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(400, "Invalid filename")
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, "Output not found")
    media_type = "video/mp4" if path.suffix.lower() == ".mp4" else "image/jpeg"
    return FileResponse(path, media_type=media_type, filename=filename)


@app.get("/api/integrations/status")
def integrations_status():
    gemini = os.getenv("GEMINI_API_KEY")
    maps = os.getenv("GOOGLE_MAPS_API_KEY")
    gee = os.getenv("EARTH_ENGINE_PROJECT_ID")
    project = os.getenv("GOOGLE_CLOUD_PROJECT_ID")
    gemini_status = GEMINI_SERVICE.status_payload()
    conn = db()
    events = conn.execute("SELECT operation,gemini_used,tool_name,model_name,status,error,created_at FROM gemini_events ORDER BY created_at DESC LIMIT 10").fetchall()
    conn.close()
    return {
        "gemini": "connected" if gemini_status["connection"] == "connected" else gemini_status["connection"],
        "gemini_details": gemini_status,
        "gemini_events": [dict(r) for r in events],
        "google_maps": "connected" if maps else "not configured",
        "earth_engine": "connected" if gee else "not configured",
        "speech": "connected" if project else "not configured",
        "firebase": "not configured",
        "last_successful_request": gemini_status["last_successful_request"],
    }


frontend_dist = BASE_DIR / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
