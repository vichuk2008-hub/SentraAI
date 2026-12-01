import { useEffect, useMemo, useRef, useState } from 'react'
import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from 'react-leaflet'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts'
import { Activity, AlertTriangle, Bot, Building2, Car, Download, FileBarChart, Headphones, Hospital, Layers3, LayoutDashboard, Map as MapIcon, Menu, Mic, Radio, Search, Settings, ShieldCheck, Siren, UploadCloud, Users, Video, X } from 'lucide-react'

const API = (import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? 'http://localhost:8000' : '')).replace(/\/$/, '')

type Dashboard = {
  sample_data: boolean
  statistics: Record<string, number>
  risks: any[]
  resources: any[]
  agent_logs: any[]
  recent_assessments: any[]
}

const navItems = [
  ['Overview Dashboard', LayoutDashboard], ['Disaster Analysis', Siren], ['Upload Centre', UploadCloud], ['Image Intelligence', Layers3], ['Video Analytics', Video], ['Damage Assessment', AlertTriangle], ['Geospatial Intelligence', MapIcon], ['Risk Prioritisation', ShieldCheck], ['Emergency Resource Planning', Hospital], ['AI Agent Control Centre', Bot], ['SENTRA Voice Assistant', Headphones], ['Reports', FileBarChart], ['Quality Audit', Activity], ['Settings', Settings],
] as const

function FitMap({points}: {points: any[]}) {
  const map = useMap()
  useEffect(() => {
    if (points.length) {
      const latLngs = points.map(p => [p.latitude, p.longitude]).filter(p => p[0] && p[1]) as [number, number][]
      if (latLngs.length) map.fitBounds(latLngs as any, {maxZoom: 13, padding: [30, 30]})
    }
  }, [points, map])
  return null
}

export default function App() {
  const [active, setActive] = useState('Overview Dashboard')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [data, setData] = useState<Dashboard | null>(null)
  const [mapData, setMapData] = useState<any>({detections: [], risks: [], resources: []})
  const [uploads, setUploads] = useState<any[]>([])
  const [assistantHistory, setAssistantHistory] = useState<any[]>([])
  const [notice, setNotice] = useState('')
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [question, setQuestion] = useState('')
  const [voiceAnswer, setVoiceAnswer] = useState('')
  const [listening, setListening] = useState(false)
  const [voiceProcessing, setVoiceProcessing] = useState(false)
  const [voicePermission, setVoicePermission] = useState<'unknown' | 'allowed' | 'denied'>('unknown')
  const recognitionRef = useRef<any>(null)
  const [damageBefore, setDamageBefore] = useState<File | null>(null)
  const [damageAfter, setDamageAfter] = useState<File | null>(null)
  const [damageResult, setDamageResult] = useState<any>(null)
  const [damageProcessing, setDamageProcessing] = useState(false)
  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [videoInterval, setVideoInterval] = useState(1)
  const [videoJob, setVideoJob] = useState<any>(null)
  const [videoProcessing, setVideoProcessing] = useState(false)
  const [geminiStatus, setGeminiStatus] = useState<any>(null)
  const [geminiGenerated, setGeminiGenerated] = useState(false)

  async function refresh() {
    const [dash, map, up] = await Promise.all([fetch(`${API}/api/dashboard`).then(r => r.json()), fetch(`${API}/api/map/detections`).then(r => r.json()), fetch(`${API}/api/uploads`).then(r => r.json())])
    setData(dash); setMapData(map); setUploads(up)
  }

  useEffect(() => { refresh(); fetch(`${API}/api/assistant/history`).then(r => r.json()).then(setAssistantHistory).catch(() => {}); fetch(`${API}/api/integrations/status`).then(r => r.json()).then(setGeminiStatus).catch(() => {}) }, [])

  async function loadDemo() {
    setNotice('Loading sample disaster scenario...')
    const res = await fetch(`${API}/api/demo/load`, {method: 'POST'})
    const body = await res.json()
    await refresh()
    setNotice(body.notice || 'Demo loaded')
  }

  async function upload() {
    if (!uploadFile) return
    setNotice('Uploading and validating file...')
    const form = new FormData(); form.append('file', uploadFile)
    const res = await fetch(`${API}/api/upload`, {method: 'POST', body: form})
    const body = await res.json()
    if (!res.ok) { setNotice(body.detail || 'Upload failed'); return }
    setNotice(`Uploaded ${body.filename}. GPS: ${body.metadata.gps}`)
    await refresh()
  }

  async function ask(text = question) {
    if (!text.trim()) return
    setListening(false)
    setVoiceProcessing(true)
    const res = await fetch(`${API}/api/assistant/query?query=${encodeURIComponent(text)}`, {method: 'POST'})
    const body = await res.json()
    setVoiceAnswer(body.answer)
    setGeminiGenerated(Boolean(body.gemini_used))
    setAssistantHistory(h => [{question: text, answer: body.answer, created_at: new Date().toISOString()}, ...h])
    setQuestion(text)
    setVoiceProcessing(false)
    if ('speechSynthesis' in window) window.speechSynthesis.speak(new SpeechSynthesisUtterance(body.answer))
  }

  function startVoice() {
    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SpeechRecognition) { setVoicePermission('denied'); setVoiceAnswer('Browser speech recognition is unavailable. Use the text input instead.'); return }
    const recognition = new SpeechRecognition(); recognition.lang = 'en-US'; recognition.continuous = false
    recognitionRef.current = recognition
    recognition.onstart = () => { setListening(true); setVoicePermission('allowed'); setVoiceAnswer('') }
    recognition.onend = () => setListening(false)
    recognition.onresult = (event: any) => { const text = event.results[0][0].transcript; setQuestion(text); ask(text) }
    recognition.onerror = (event: any) => { setListening(false); setVoicePermission(event.error === 'not-allowed' ? 'denied' : 'unknown'); setVoiceAnswer(`Voice recognition error: ${event.error}. Check microphone permission or use text input.`) }
    try { recognition.start() } catch { setVoiceAnswer('Microphone could not be started. Use the text input alternative.') }
  }

  function stopVoice() {
    recognitionRef.current?.stop()
    setListening(false)
  }

  const stats = data?.statistics || {images_processed: 0, objects_detected: 0, buildings: 0, damaged_infrastructure: 0, people: 0, vehicles: 0, affected_areas: 0, high_priority: 0, resources_available: 0, active_jobs: 0}

  const statCards = [
    ['Images processed', stats.images_processed, Activity], ['Objects detected', stats.objects_detected, Search], ['People detected', stats.people, Users], ['Vehicles', stats.vehicles, Car], ['Affected areas', stats.affected_areas, AlertTriangle], ['High priority', stats.high_priority, Siren],
  ] as const

  const chartData = [
    {name: 'People', value: stats.people}, {name: 'Vehicles', value: stats.vehicles}, {name: 'Buildings', value: stats.buildings}, {name: 'Other', value: Math.max(0, stats.objects_detected - stats.people - stats.vehicles - stats.buildings)},
  ]
  const riskData = (data?.risks || []).map(r => ({name: r.name, score: r.score}))
  const allPoints = [...(mapData.risks || []), ...(mapData.resources || [])]

  function DashboardView() {
    return <>
      <div className="page-heading">
        <div><p className="eyebrow">OPERATIONS / LIVE OVERVIEW</p><h1>Disaster Intelligence</h1><p className="brand-tagline">See the Impact. Predict the Risk. Coordinate the Response.</p></div>
        <div className="heading-actions"><span className="gemini-badge" title="Gemini integration status">Gemini: {geminiStatus?.gemini_details?.configured ? (geminiStatus?.gemini === 'connected' ? 'Connected' : 'Configured') : 'Not configured'}</span><button className="btn secondary" onClick={loadDemo}>Load demo disaster</button><button className="mic-button" onClick={startVoice} aria-label="Activate SENTRA Voice"><Mic size={19}/></button></div>
      </div>
      {notice && <div className="notice" role="status">{notice}</div>}
      {data?.sample_data && <div className="sample-banner">SAMPLE DATA - Demonstration scenario only; coordinates and detections are not real-world observations.</div>}
      <section className="stat-grid" aria-label="Disaster statistics">
        {statCards.map(([label, value, Icon]) => <article className="stat-card" key={label}><div><span>{label}</span><strong>{value}</strong></div><Icon size={21}/></article>)}
      </section>
      <section className="dashboard-grid">
        <article className="panel map-panel"><div className="panel-head"><div><p>GEOSPATIAL SITUATION</p><h2>Active risk zones</h2></div><span className="live"><i/> LIVE</span></div>
          <MapContainer center={[10.787, 79.138]} zoom={12} scrollWheelZoom className="leaflet-map">
            <TileLayer attribution="&copy; OpenStreetMap" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
            <FitMap points={allPoints}/>
            {(mapData.risks || []).map((r: any) => <CircleMarker key={r.name} center={[r.latitude, r.longitude]} radius={r.category === 'HIGH PRIORITY' ? 13 : 9} pathOptions={{color: r.category === 'HIGH PRIORITY' ? '#ff5252' : r.category === 'MEDIUM PRIORITY' ? '#ffc857' : '#32d7d1', fillOpacity: .65}}><Popup><b>{r.name}</b><br/>Risk {r.score}: {r.category}<br/>Sample: {r.is_demo ? 'Yes' : 'No'}</Popup></CircleMarker>)}
            {(mapData.resources || []).map((r: any) => <CircleMarker key={r.name} center={[r.latitude, r.longitude]} radius={7} pathOptions={{color:'#54a6ff', fillOpacity:.9}}><Popup><b>{r.name}</b><br/>{r.resource_type} - {r.available} available</Popup></CircleMarker>)}
          </MapContainer>
        </article>
        <article className="panel"><div className="panel-head"><div><p>DETECTION MIX</p><h2>Object distribution</h2></div></div><div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData}><XAxis dataKey="name" tick={{fill:'#91a1b7',fontSize:11}}/><YAxis tick={{fill:'#91a1b7',fontSize:11}}/><Tooltip/><Bar dataKey="value" fill="#3f9cff" radius={[3,3,0,0]}/></BarChart></ResponsiveContainer></div></article>
      </section>
      <section className="lower-grid">
        <article className="panel"><div className="panel-head"><div><p>PRIORITY ANALYSIS</p><h2>Risk ranking</h2></div></div><div className="risk-list">{(data?.risks || []).map(r => <div className="risk-row" key={r.name}><div><b>{r.name}</b><span>{r.category}</span></div><strong>{r.score}</strong></div>)}{!data?.risks?.length && <p className="empty">Load the demo or run an assessment to populate risk records.</p>}</div></article>
        <article className="panel"><div className="panel-head"><div><p>AGENT SYSTEM</p><h2>Execution status</h2></div><span className="status-ok">{data?.agent_logs?.length ? 'OPERATIONAL' : 'IDLE'}</span></div><div className="agent-list">{(data?.agent_logs || []).slice(0,5).map((a,i) => <div className="agent-row" key={i}><span className="agent-dot"/><div><b>{a.agent_name}</b><small>{a.task}</small></div><em>{a.status}</em></div>)}{!data?.agent_logs?.length && <p className="empty">No agent executions recorded.</p>}</div></article>
      </section>
    </>
  }

  function UploadView() {
    return <><div className="page-heading"><div><p className="eyebrow">MULTI-SOURCE INPUT</p><h1>Upload Centre</h1></div></div><div className="module-grid"><article className="panel upload-panel"><UploadCloud size={38}/><h2>Upload imagery or geospatial data</h2><p>JPG, PNG, TIFF, MP4, MOV, GeoJSON, CSV. Maximum 100 MB.</p><label className="file-label"><input type="file" accept=".jpg,.jpeg,.png,.tif,.tiff,.mp4,.avi,.mov,.geojson,.csv" onChange={e => setUploadFile(e.target.files?.[0] || null)}/>{uploadFile?.name || 'Choose file'}</label><button className="btn primary" disabled={!uploadFile} onClick={upload}>Upload and validate</button>{notice && <p className="notice-inline">{notice}</p>}</article><article className="panel"><div className="panel-head"><div><p>UPLOAD HISTORY</p><h2>Recent files</h2></div></div><div className="table"><div className="table-row head"><span>File</span><span>Status</span><span>Metadata</span></div>{uploads.map(u => <div className="table-row" key={u.id}><span>{u.filename}</span><span>{u.status}</span><span>GPS: {u.metadata.gps}</span></div>)}{!uploads.length && <p className="empty">No uploads recorded.</p>}</div></article></div></>
  }

  function MapView() { return <><div className="page-heading"><div><p className="eyebrow">SPATIAL OPERATIONS</p><h1>Geospatial Intelligence</h1></div></div><article className="panel map-full"><MapContainer center={[10.787,79.138]} zoom={12} className="leaflet-map"><TileLayer attribution="&copy; OpenStreetMap" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"/><FitMap points={allPoints}/>{mapData.risks.map((r:any)=><CircleMarker key={r.name} center={[r.latitude,r.longitude]} radius={12} pathOptions={{color:'#ff5252',fillOpacity:.7}}><Popup>{r.name}<br/>Score {r.score}<br/>Coordinates: {r.latitude}, {r.longitude}</Popup></CircleMarker>)}{mapData.resources.map((r:any)=><CircleMarker key={r.name} center={[r.latitude,r.longitude]} radius={8} pathOptions={{color:'#54a6ff',fillOpacity:.9}}><Popup>{r.name}<br/>{r.resource_type}</Popup></CircleMarker>)}</MapContainer></article></> }

  function VoiceView() { return <><div className="page-heading"><div><p className="eyebrow">SIGNATURE INTERFACE</p><h1>SENTRA Voice — Your Disaster Intelligence Assistant</h1></div></div><section className="voice-layout"><article className="voice-core"><button className={`voice-mic ${listening?'listening':''}`} onClick={listening?stopVoice:startVoice} aria-label={listening?'Stop voice command':'Start voice command'}><Mic size={34}/></button><h2>{voiceProcessing?'Processing...':listening?'Listening...':'Your Voice. Your Intelligence.'}</h2><p className="permission-status">Microphone: {voicePermission === 'allowed' ? 'Allowed' : voicePermission === 'denied' ? 'Permission required' : 'Not checked'}</p>{listening&&<button className="btn secondary stop-listening" onClick={stopVoice}>Stop listening</button>}<p>Ask about risks, people, vehicles, hospitals, resources, reports or navigation.</p><div className="voice-input"><label className="sr-only" htmlFor="voice-query">Voice command text alternative</label><input id="voice-query" value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>e.key==='Enter'&&ask()} placeholder="Type a command as an accessible alternative"/><button onClick={()=>ask()} disabled={voiceProcessing} aria-label="Submit text command"><Search size={18}/></button></div>{voiceAnswer&&<div className="voice-answer" role="status"><span>SENTRA RESPONSE</span>{geminiGenerated&&<small className="gemini-generated">Gemini-generated response</small>}<p>{voiceAnswer}</p><button className="btn secondary playback-button" onClick={()=>{if('speechSynthesis' in window) window.speechSynthesis.speak(new SpeechSynthesisUtterance(voiceAnswer))}}><Headphones size={15}/> Play response</button></div>}</article><article className="panel conversation"><div className="panel-head"><div><p>CONVERSATION</p><h2>Recent requests</h2></div></div>{assistantHistory.map((h,i)=><div className="chat-row" key={i}><b>{h.question}</b><p>{h.answer}</p><small>{h.created_at?new Date(h.created_at).toLocaleString():''}</small></div>)}{!assistantHistory.length&&<p className="empty">No commands recorded.</p>}</article></section></> }

  function UploadsReportView() { return <><div className="page-heading"><div><p className="eyebrow">DOCUMENTATION</p><h1>Reports & Export</h1></div></div><section className="module-grid"><article className="panel"><FileBarChart size={32}/><h2>Disaster assessment report</h2><p>Exports contain current backend records only. Demo data is labelled.</p><div className="action-row"><a className="btn primary" href={`${API}/api/export/csv/demo-assessment`}><Download size={16}/> Download CSV</a><a className="btn secondary" href={`${API}/api/export/geojson/demo-assessment`} target="_blank">Download GeoJSON</a></div></article><article className="panel"><div className="panel-head"><div><p>DATA LIMITATIONS</p><h2>Assessment notice</h2></div></div><ul className="notice-list"><li>No specialised damage model configured.</li><li>Missing GPS metadata remains NOT GEOREFERENCED.</li><li>Risk scores are prioritisation aids, not validated predictions.</li><li>Road safety is not verified by the current application.</li></ul></article></section></> }

  function SettingsView() { const [integrations,setIntegrations]=useState<any>(null); useEffect(()=>{fetch(`${API}/api/integrations/status`).then(r=>r.json()).then(setIntegrations).catch(()=>{})},[]); return <><div className="page-heading"><div><p className="eyebrow">SYSTEM CONFIGURATION</p><h1>Google Integrations</h1></div></div><div className="integrations-grid">{integrations&&Object.entries(integrations).filter(([k])=>!['last_successful_request','gemini_details','gemini_events'].includes(k)).map(([name,status])=><article className="panel integration" key={name}><div><h2>{name.split('_').join(' ')}</h2><p>{status as string}</p></div><span className={status==='connected'?'configured':'not-configured'}>{status==='connected'?'Connected':'Not configured'}</span></article>)}</div>{integrations?.gemini_details&&<article className="panel gemini-status-panel"><div className="panel-head"><div><p>GOOGLE GEMINI</p><h2>AI integration status</h2></div><span className={integrations.gemini_details.connection==='connected'?'configured':'not-configured'}>{integrations.gemini_details.connection==='connected'?'Connected':integrations.gemini_details.connection}</span></div><div className="gemini-status-grid"><div><span>API configured</span><b>{integrations.gemini_details.configured?'Yes':'No'}</b></div><div><span>Model</span><b>{integrations.gemini_details.model}</b></div><div><span>Last successful request</span><b>{integrations.gemini_details.last_successful_request||'None'}</b></div></div>{integrations.gemini_details.recent_errors?.length>0&&<p className="notice-inline">Recent error: {integrations.gemini_details.recent_errors[0]}</p>}{integrations.gemini_events?.length>0&&<div className="gemini-event-list">{integrations.gemini_events.slice(0,5).map((event:any,index:number)=><div key={index}><span>{event.operation}</span><b>{event.gemini_used?'Gemini used':'Fallback'}</b><small>{event.created_at}</small></div>)}</div>}</article>}<article className="panel env-note"><b>Environment variables</b><code>GEMINI_API_KEY · GOOGLE_MAPS_API_KEY · GOOGLE_CLOUD_PROJECT_ID · GOOGLE_APPLICATION_CREDENTIALS · EARTH_ENGINE_PROJECT_ID</code></article></> }

  function QualityView() { return <><div className="page-heading"><div><p className="eyebrow">QUALITY ASSURANCE</p><h1>Quality Audit</h1></div></div><div className="quality-grid"><article className="panel"><h2>Backend validation</h2><p><span className="severity low">INFORMATIONAL</span> API syntax compiled. Live endpoint testing required after dependencies are installed.</p></article><article className="panel"><h2>Security baseline</h2><p><span className="severity medium">MEDIUM</span> File size/type validation implemented. Authentication and rate limiting are pending.</p></article><article className="panel"><h2>Accessibility</h2><p><span className="severity low">INFORMATIONAL</span> Semantic controls, labels and visible focus styles included.</p></article><article className="panel"><h2>Performance</h2><p><span className="severity medium">MEDIUM</span> Client pagination, YOLO worker isolation and video pipeline remain pending.</p></article></div></> }

  function SimpleModule({title,kicker,icon:Icon,children}:any){return <><div className="page-heading"><div><p className="eyebrow">{kicker}</p><h1>{title}</h1></div></div><article className="panel simple-module"><Icon size={38}/><h2>{title}</h2>{children}</article></>}

  let view
  if(active==='Overview Dashboard') view=<DashboardView/>
  else if(active==='Upload Centre') view=<UploadView/>
  else if(active==='Geospatial Intelligence') view=<MapView/>
  else if(active==='SENTRA Voice Assistant') view=<VoiceView/>
  else if(active==='Reports') view=<UploadsReportView/>
  else if(active==='Settings') view=<SettingsView/>
  else if(active==='Quality Audit') view=<QualityView/>
  else if(active==='AI Agent Control Centre') view=<SimpleModule title="AI Agent Control Centre" kicker="ORCHESTRATION" icon={Bot}><p>Live execution logs are sourced from the backend agent log table.</p><button className="btn primary" onClick={async()=>{await fetch(`${API}/api/analysis/start`,{method:'POST'});await refresh();setNotice('Assessment workflow completed using actual database records.')}}>Run assessment workflow</button><div className="agent-list">{(data?.agent_logs||[]).map((a,i)=><div className="agent-row" key={i}><span className="agent-dot"/><div><b>{a.agent_name}</b><small>{a.task}</small></div><em>{a.status}</em></div>)}</div></SimpleModule>
  else if(active==='Risk Prioritisation') view=<SimpleModule title="Risk Prioritisation" kicker="EXPLAINABLE SCORING" icon={ShieldCheck}><div className="risk-list">{(data?.risks||[]).map((r:any)=><div className="risk-row" key={r.name}><div><b>{r.name}</b><span>{r.reasons}</span></div><strong>{r.score}</strong></div>)}</div></SimpleModule>
  else if(active==='Emergency Resource Planning') view=<SimpleModule title="Emergency Resource Planning" kicker="DEPLOYMENT SUPPORT" icon={Hospital}><div className="resource-grid">{(data?.resources||[]).map((r:any)=><div className="resource-item" key={r.name}><b>{r.name}</b><span>{r.resource_type}</span><strong>{r.available} available</strong></div>)}</div></SimpleModule>
  else if(active==='Image Intelligence') view=<SimpleModule title="Image Intelligence" kicker="COMPUTER VISION" icon={Layers3}><p>Ultralytics YOLO loads only when `ultralytics` is installed and a model is available. No detections are fabricated.</p>{uploads.map(u=><button className="btn secondary upload-result" key={u.id} onClick={async()=>{const r=await fetch(`${API}/api/detection/run?upload_id=${u.id}`,{method:'POST'});const b=await r.json();setNotice(`${b.model_status}: ${b.detections.length} real detections if inference succeeded`)}}>Run YOLO on {u.filename}</button>)}</SimpleModule>
  else if(active==='Damage Assessment') view=<><div className="page-heading"><div><p className="eyebrow">PRELIMINARY IMAGE COMPARISON</p><h1>Damage Assessment</h1></div></div><section className="module-grid"><article className="panel damage-upload"><h2>Before-and-after comparison</h2><div className="damage-inputs"><label>Before disaster image<input type="file" accept=".jpg,.jpeg,.png" onChange={e=>setDamageBefore(e.target.files?.[0]||null)}/></label><label>After disaster image<input type="file" accept=".jpg,.jpeg,.png" onChange={e=>setDamageAfter(e.target.files?.[0]||null)}/></label></div><button className="btn primary" disabled={!damageBefore||!damageAfter||damageProcessing} onClick={async()=>{setDamageProcessing(true);const form=new FormData();form.append('before',damageBefore as File);form.append('after',damageAfter as File);const response=await fetch(`${API}/api/damage-assessment/run`,{method:'POST',body:form});const body=await response.json();if(!response.ok){setNotice(body.detail||'Damage comparison failed')}else{setDamageResult(body);setNotice('Preliminary visual comparison completed')};setDamageProcessing(false)}}>{damageProcessing?'Processing images...':'Run comparison'}</button>{notice&&<p className="notice-inline">{notice}</p>}</article>{damageResult&&<article className="panel damage-results"><h2>{damageResult.category}</h2><div className="comparison-images"><div><span>Before</span><img src={`${API}${damageResult.before_url}`} alt="Before-disaster comparison image"/></div><div><span>After</span><img src={`${API}${damageResult.after_url}`} alt="After-disaster comparison image"/></div><div><span>Difference heatmap</span><img src={`${API}${damageResult.heatmap_url}`} alt="OpenCV difference heatmap"/></div></div><div className="comparison-stats"><span>Changed pixels<strong>{(damageResult.changed_pixel_ratio*100).toFixed(2)}%</strong></span><span>Mean difference<strong>{damageResult.mean_difference}</strong></span><span>SSIM<strong>{damageResult.ssim_score}</strong></span></div><a className="btn secondary" href={`${API}${damageResult.heatmap_url}`} download><Download size={15}/> Download heatmap</a><p className="limitations">{damageResult.limitation || damageResult.limitations}</p></article>}</section></>
  else if(active==='Disaster Analysis') view=<SimpleModule title="Disaster Analysis" kicker="ASSESSMENT WORKFLOW" icon={Siren}><p>Load the demo, inspect the map and run the agent workflow to create a unified assessment from current backend records.</p><button className="btn primary" onClick={loadDemo}>Load demo disaster</button></SimpleModule>
  else if(active==='Video Analytics') view=<><div className="page-heading"><div><p className="eyebrow">FRAME PIPELINE</p><h1>Video Analytics</h1></div></div><section className="module-grid"><article className="panel damage-upload"><h2>UAV video processing</h2><label className="file-label"><input type="file" accept=".mp4,.avi,.mov" onChange={e=>setVideoFile(e.target.files?.[0]||null)}/>{videoFile?.name||'Choose MP4, AVI or MOV'}</label><label className="interval-label">Frame interval (seconds)<input type="number" min="0.25" max="30" step="0.25" value={videoInterval} onChange={e=>setVideoInterval(Number(e.target.value))}/></label><button className="btn primary" disabled={!videoFile||videoProcessing} onClick={async()=>{setVideoProcessing(true);const form=new FormData();form.append('file',videoFile as File);const response=await fetch(`${API}/api/video/upload?frame_interval=${videoInterval}`,{method:'POST',body:form});const body=await response.json();if(!response.ok){setNotice(body.detail||'Video upload failed');setVideoProcessing(false);return}setVideoJob(body);const poll=async()=>{const statusResponse=await fetch(`${API}/api/video/status/${body.id}`);const status=await statusResponse.json();setVideoJob(status);if(status.status==='queued'||status.status==='processing'){setTimeout(poll,1500)}else{setVideoProcessing(false)}};poll()}}>{videoProcessing?'Processing in background...':'Upload and process'}</button>{notice&&<p className="notice-inline">{notice}</p>}</article><article className="panel video-results"><div className="panel-head"><div><p>PROCESSING STATUS</p><h2>{videoJob?.status||'Waiting'}</h2></div></div>{videoJob?.status==='completed'&&videoJob.summary&&<><div className="comparison-stats"><span>Duration<strong>{videoJob.summary.duration_seconds}s</strong></span><span>Frames<strong>{videoJob.summary.frames_processed}</strong></span><span>Total detections<strong>{videoJob.summary.total_detections}</strong></span><span>People<strong>{videoJob.summary.people_detected}</strong></span><span>Vehicles<strong>{videoJob.summary.vehicles_detected}</strong></span></div><video controls preload="metadata" src={`${API}${videoJob.annotated_url}`} aria-label="Annotated processed UAV video"/><a className="btn primary" href={`${API}${videoJob.annotated_url}`} download><Download size={15}/> Download annotated video</a></>}{videoJob?.status==='failed'&&<p className="notice-inline">{videoJob.error}</p>}{videoJob&&(videoJob.status==='queued'||videoJob.status==='processing')&&<p className="empty">Frames are being sampled and annotated in the background.</p>}</article></section></>

  return <div className="app-shell"><aside className={sidebarOpen?'sidebar open':'sidebar'}><div className="brand"><div className="brand-mark"><img src="/sentra-logo.svg" alt="SENTRA AI logo" width="28" height="28"/></div><div><b>SENTRA <span>AI</span></b><small>DISASTER INTELLIGENCE</small></div><button className="close-nav" onClick={()=>setSidebarOpen(false)}><X size={18}/></button></div><nav aria-label="Primary navigation">{navItems.map(([label,Icon])=>{const activeItem=active===label;return <button key={label} className={activeItem?'nav-item active':'nav-item'} onClick={()=>{setActive(label);setSidebarOpen(false)}}><Icon size={17}/><span>{label}</span>{label==='Emergency Resource Planning'&&<i className="nav-dot"/>}</button>})}</nav><div className="operator"><div className="operator-avatar">ER</div><div><b>Emergency Operator</b><small><i/> System online</small></div></div></aside>{sidebarOpen&&<button className="backdrop" onClick={()=>setSidebarOpen(false)} aria-label="Close navigation"/>}<main className="main-content"><header className="topbar"><button className="menu-button" onClick={()=>setSidebarOpen(true)} aria-label="Open navigation"><Menu size={20}/></button><div className="status-pill"><Radio size={14}/><span>Command network</span><b>Connected</b></div><div className="top-actions"><button className="icon-button" aria-label="Search"><Search size={18}/></button><button className="icon-button alert" aria-label="Alerts"><AlertTriangle size={18}/></button></div></header><div className="page-content">{view}</div></main></div>
}
