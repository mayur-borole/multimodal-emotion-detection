import React, {useState, useRef, useEffect} from 'react'
import api, { API_BASE_URL } from '../api'
import { motion } from 'framer-motion'

export default function ImagePage(){
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [sampleList, setSampleList] = useState([])
  const [labels, setLabels] = useState([])
  const [showAllSamples, setShowAllSamples] = useState(false)
  const [selectedSample, setSelectedSample] = useState(null)
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const [capturing, setCapturing] = useState(false)

  const onSubmit = async ()=>{
    setError(null)
    if(!file) { setError('No file selected'); return }
    setLoading(true)
    try{
      const fd = new FormData()
      fd.append('file', file)
      const res = await api.post('/api/predict-image', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
      setResult(res.data)
    }catch(e){
      setError(e?.response?.data || e.message || 'Request failed')
      setResult(null)
    }finally{ setLoading(false) }
  }

  const startCamera = async ()=>{
    try{
      const s = await navigator.mediaDevices.getUserMedia({ video: true })
      videoRef.current.srcObject = s
      await videoRef.current.play()
      setCapturing(true)
    }catch(e){ alert('Unable to access camera: ' + e.message) }
  }

  const stopCamera = ()=>{
    if(videoRef.current && videoRef.current.srcObject){
      videoRef.current.srcObject.getTracks().forEach(t=>t.stop())
      videoRef.current.srcObject = null
    }
    setCapturing(false)
  }

  const captureImage = async ()=>{
    if(!videoRef.current) return
    const w = 320, h = 240
    const ctx = canvasRef.current.getContext('2d')
    canvasRef.current.width = w; canvasRef.current.height = h
    ctx.drawImage(videoRef.current, 0, 0, w, h)
    const dataUrl = canvasRef.current.toDataURL('image/jpeg', 0.9)
    const blob = await (await fetch(dataUrl)).blob()
    const fd = new FormData(); fd.append('file', blob, 'capture.jpg')
    setError(null)
    setLoading(true)
    try{
      const res = await api.post('/api/predict-image', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
      setResult(res.data)
    }catch(e){
      setError(e?.response?.data || e.message || 'Request failed')
      setResult(null)
    }finally{ setLoading(false) }
  }

  useEffect(()=>{
    // fetch available sample images from backend (no default limit — backend returns full list)
    let cancelled = false
    api.get('/api/sample-images').then(res=>{
      if(cancelled) return
      const list = res.data || []
      setSampleList(list)
      // compute label set
      const labs = Array.from(new Set(list.map(x=>x.label).filter(Boolean))).sort()
      setLabels(labs)
      if(list.length>0) setSelectedSample(list[0].path)
    }).catch(e=>{
      // non-fatal, just leave sampleList empty
      console.warn('sample-images fetch failed', e)
    })
    return ()=>{ cancelled = true }
  }, [])

  const analyzeSample = async ()=>{
    setError(null)
    if(!selectedSample){ setError('No sample selected'); return }
    setLoading(true)
    try{
      const res = await api.get('/api/predict-image-sample', { params: { path: selectedSample } })
      setResult(res.data)
    }catch(e){
      setError(e?.response?.data || e.message || 'Request failed')
      setResult(null)
    }finally{ setLoading(false) }
  }

  return (
    <motion.section initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.35 }}>
      <h2 className="text-xl font-semibold mb-4">Image Analysis</h2>
      <div className="mb-2">
        <input type="file" accept="image/*" onChange={e=>setFile(e.target.files[0])} />
        <button onClick={onSubmit} className="ml-2 px-3 py-1 bg-indigo-600 text-white">Analyze Upload</button>
      </div>

      <div className="mb-3">
        <div className="text-sm mb-1">Or analyze a sample image from the dataset</div>
        <div className="flex items-center space-x-2">
          <select value={selectedSample || ''} onChange={e=>setSelectedSample(e.target.value)} className="border rounded px-2 py-1 mr-2">
            {(showAllSamples ? sampleList : sampleList.slice(0, 200)).map(s=> <option key={s.path} value={s.path}>{s.label ? `${s.label} — ${s.path.split('/').pop()}` : s.path}</option>) }
          </select>
          <button onClick={analyzeSample} className="px-3 py-1 bg-indigo-600 text-white">Analyze Sample</button>
          <button onClick={()=>setShowAllSamples(v=>!v)} className="px-2 py-1 bg-gray-200 text-sm">{showAllSamples ? 'Show First 200' : 'Show All'}</button>
        </div>
        {/* labels summary removed per user request */}
        {selectedSample && <div className="mt-3">
          <img alt="sample preview" src={`${API_BASE_URL}/api/sample-image-file?path=${encodeURIComponent(selectedSample)}`} className="w-48 rounded shadow" />
        </div>}
      </div>

        <motion.div className="mb-4 border p-3 rounded" whileHover={{ y: -4 }} transition={{ type: 'spring', stiffness: 120 }}>
        <div className="mb-2">Or capture from webcam</div>
        <motion.video ref={videoRef} className="w-80 bg-black rounded" playsInline muted initial={{ opacity: 0 }} animate={{ opacity: capturing ? 1 : 0.4 }} transition={{ duration: 0.5 }} />
        <canvas ref={canvasRef} style={{ display: 'none' }} />
        <div className="mt-2">
          {!capturing && <button onClick={startCamera} className="px-3 py-1 bg-green-600 text-white">Start Camera</button>}
          {capturing && <><button onClick={captureImage} className="px-3 py-1 bg-indigo-600 text-white">Capture & Analyze</button>
          <button onClick={stopCamera} className="ml-2 px-3 py-1 bg-red-600 text-white">Stop Camera</button></>}
        </div>
        </motion.div>

      {loading && <div className="mt-3 text-sm text-gray-600">Analyzing...</div>}
      {error && <div className="mt-3 text-sm text-red-600">Error: {typeof error === 'string' ? error : JSON.stringify(error)}</div>}
      {result && (
        <div className="mt-4 bg-gray-100 p-3 rounded">
          <div className="font-medium">Detected mood: <span className="font-semibold">{result.mood}</span> {result.exact_match && <span className="ml-2 text-sm text-green-600">(exact)</span>}</div>
          {result.nearest && (
            <div className="mt-2 text-sm">
              <div className="font-medium">Nearest samples:</div>
              <ul className="list-disc pl-5">
                {result.nearest.map((n,i)=>(<li key={i}>{n.label} — {n.path ? n.path.split('/').pop() : 'unknown'} (score: {n.score.toFixed(3)})</li>))}
              </ul>
            </div>
          )}
          {result.probabilities && <div className="text-sm text-gray-600">Probabilities: {JSON.stringify(result.probabilities)}</div>}
          {result.suggestions && (
            <div className="mt-2">
              <div className="font-medium">Suggestions:</div>
              <ul className="list-disc pl-5 text-sm mt-1">
                {result.suggestions.map((s, i)=>(<li key={i}>{s}</li>))}
              </ul>
            </div>
          )}
        </div>
      )}
    </motion.section>
  )
}
