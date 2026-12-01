# SENTRA AI

### Smart Emergency Navigation, Tracking and Response Architecture

**See the Impact. Predict the Risk. Coordinate the Response.**

SENTRA AI is an intelligent disaster assessment and emergency response platform that combines satellite imagery, UAV data, computer vision, geospatial intelligence and multi-agent AI to identify disaster impacts, assess risks and recommend actionable emergency response strategies.

**Indian roots. Global vision.**

## Problem statement

Disaster response teams need faster access to evidence-based impact assessment, priority locations, nearby facilities, accessible routes and explainable resource recommendations. SENTRA AI connects imagery, maps, deterministic risk scoring and specialist AI agents in one operational interface.

## Key features

- Image and video upload with metadata and file validation
- Ultralytics YOLO object detection when the model is available
- Preliminary before-and-after visual-change assessment with OpenCV and SSIM
- UAV video frame sampling and annotated video processing
- Leaflet geospatial risk and resource visualisation
- Deterministic explainable risk prioritisation
- Specialist agentic assessment workflow
- Gemini-grounded assistant with deterministic backend fallback
- SENTRA Voice browser speech recognition and speech synthesis
- CSV, GeoJSON and structured assessment report exports
- SQLite persistence for demo and operational records

## System architecture

React and Vite provide the command-centre frontend. FastAPI provides REST services, SQLite persistence, file handling and background video processing. OpenCV and Ultralytics perform visual analysis. Leaflet renders geographic records. Gemini is optional and grounds responses only in backend records.

## Agent architecture

- Orchestrator Agent coordinates the workflow.
- Data and Detection Agent inspects sources and detection records.
- Damage Assessment Agent runs preliminary visual-change assessment.
- Geospatial and Risk Agent maps evidence and applies transparent scoring.
- Emergency Response Agent recommends resources and priorities.

## Technology stack

- React, TypeScript and Vite
- Leaflet, React-Leaflet and Recharts
- FastAPI and SQLite
- OpenCV, Pillow and optional Ultralytics YOLO
- Browser Web Speech API and Gemini REST integration

## Local setup

Backend:

```powershell
cd sentra-ai/backend
py -3 -m pip install -r requirements.txt
py -3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
cd sentra-ai/frontend
npm install
npm run dev
```

Open http://localhost:5173. API documentation is at http://127.0.0.1:8000/docs.

## Environment configuration

Copy `.env.example` to `.env` and configure only the services you use:

```text
GEMINI_API_KEY=
GOOGLE_MAPS_API_KEY=
GOOGLE_CLOUD_PROJECT_ID=
GOOGLE_APPLICATION_CREDENTIALS=
EARTH_ENGINE_PROJECT_ID=
```

Never commit secrets or credential files.

## Testing

```powershell
cd sentra-ai/backend
py -3 -m pip install pytest httpx
py -3 -m pytest -q
```

```powershell
cd sentra-ai/frontend
npm run build
npm audit
```

## Production container

```powershell
cd sentra-ai
docker build -t sentra-ai .
docker run --rm -p 8080:8080 -e PORT=8080 sentra-ai
```

## Google Cloud Run

After authenticating with Google Cloud CLI:

```powershell
gcloud run deploy sentra-ai --source . --region REGION --allow-unauthenticated
```

Set secrets through Google Secret Manager or Cloud Run environment configuration. Do not place keys in Docker or frontend files. Renaming or replacing a deployed service requires an explicit Cloud Run operation and is not performed automatically.

## Google Gemini integration

SENTRA AI uses the official `google-genai` Python SDK from the backend. Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in the server environment.

Gemini is used for:

- SENTRA Voice intent response generation
- Evidence-grounded disaster assessment summaries
- Explainable priority and emergency response summaries
- Structured assessment report summaries

The permitted tool set is allowlisted in backend code and can only retrieve existing SQLite-backed records. Gemini cannot dispatch resources or directly execute system commands. Numeric scores remain deterministic Python calculations. Successful Gemini text must be valid JSON and is otherwise rejected in favour of the deterministic fallback.

`/api/integrations/status` reports API configuration, connection state, model, last successful request and recent safe error categories. Gemini usage is also indicated as `gemini_used: true` only after a successful validated SDK response.

## Known limitations

- Sample coordinates and detections are explicitly labelled.
- YOLO detections depend on model availability.
- Visual-change scores do not establish verified structural damage.
- Missing telemetry is reported as NOT GEOREFERENCED.
- Gemini and optional Google integrations depend on credentials.
