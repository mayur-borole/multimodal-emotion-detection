import React, {useState, useRef} from 'react'
import api from '../api'
import { motion } from 'framer-motion'

export default function AudioPage(){
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [recording, setRecording] = useState(false)
  const recorderRef = useRef(null)
  const chunksRef = useRef([])

  const onSubmit = async ()=>{
    setError(null)
    if(!file){ setError('No audio file selected'); return }
    setLoading(true)
    try{
      const fd = new FormData()
      fd.append('file', file)
      const res = await api.post('/api/predict-audio', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
      setResult(res.data)
    }catch(e){
      setError(e?.response?.data || e.message || 'Request failed')
      setResult(null)
    }finally{ setLoading(false) }
  }

  const startRecord = async ()=>{
    try{
      const s = await navigator.mediaDevices.getUserMedia({ audio: true })
      const rec = new MediaRecorder(s)
      rec.ondataavailable = e=>{ if(e.data && e.data.size>0) chunksRef.current.push(e.data) }
      rec.onstop = async ()=>{
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' })
        chunksRef.current = []
        const fd = new FormData(); fd.append('file', blob, 'recording.webm')
        try{
          setLoading(true)
          const res = await api.post('/api/predict-audio', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
          setResult(res.data)
        }catch(e){
          setError(e?.response?.data || e.message || 'Request failed')
          setResult(null)
        }finally{ setLoading(false); s.getTracks().forEach(t=>t.stop()) }
        s.getTracks().forEach(t=>t.stop())
      }
      rec.start()
      recorderRef.current = rec
      setRecording(true)
    }catch(e){ alert('Unable to access microphone: ' + e.message) }
  }

  const stopRecord = ()=>{
    if(recorderRef.current){ recorderRef.current.stop(); setRecording(false); recorderRef.current = null }
  }

  return (
    <motion.section initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.35 }}>
      <h2 className="text-xl font-semibold mb-4">Audio Analysis</h2>
      <div className="mb-2">
        <input type="file" accept="audio/*" onChange={e=>setFile(e.target.files[0])} />
        <button onClick={onSubmit} className="ml-2 px-3 py-1 bg-indigo-600 text-white">Analyze Upload</button>
      </div>

      <motion.div className="mb-4 border p-3 rounded" whileHover={{ y: -3 }} transition={{ type: 'spring', stiffness: 120 }}>
        <div className="mb-2">Or record from microphone</div>
        {!recording && <motion.button whileTap={{ scale: 0.98 }} onClick={startRecord} className="px-3 py-1 bg-green-600 text-white">Start Recording</motion.button>}
        {recording && <motion.button whileTap={{ scale: 0.98 }} onClick={stopRecord} className="ml-2 px-3 py-1 bg-red-600 text-white">Stop & Analyze</motion.button>}
      </motion.div>

      {loading && <div className="mt-3 text-sm text-gray-600">Analyzing audio...</div>}
      {error && <div className="mt-3 text-sm text-red-600">Error: {typeof error === 'string' ? error : JSON.stringify(error)}</div>}
      {result && <pre className="mt-4 bg-gray-100 p-3 rounded">{JSON.stringify(result, null, 2)}</pre>}
    </motion.section>
  )
}
