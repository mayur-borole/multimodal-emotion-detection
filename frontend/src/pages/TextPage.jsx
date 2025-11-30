import React, {useState, useEffect} from 'react'
import api from '../api'
import { motion } from 'framer-motion'

export default function TextPage(){
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [samples, setSamples] = useState({train:[], val:[], test:[]})
  const [showAllTextSamples, setShowAllTextSamples] = useState(false)

  useEffect(()=>{
    api.get('/api/sample-texts').then(res=>setSamples(res.data)).catch(()=>{})
  }, [])

  const onSubmit = async ()=>{
    if(!text) return
    setError(null)
    if(!text){ setError('Enter some text'); return }
    setLoading(true)
    try{
      const fd = new FormData()
      fd.append('text', text)
      const res = await api.post('/api/predict-text', fd)
      setResult(res.data)
    }catch(e){
      setError(e?.response?.data || e.message || 'Request failed')
      setResult(null)
    }finally{ setLoading(false) }
  }

  const useSample = (s)=>{ setText(s) }

  return (
    <motion.section initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.35 }}>
      <h2 className="text-xl font-semibold mb-4">Text Analysis</h2>
      <div className="mb-3 grid grid-cols-1 md:grid-cols-2 gap-4">
        <textarea className="w-full p-2 border rounded" value={text} onChange={e=>setText(e.target.value)} rows={5} />
        <div>
          <div className="mb-2 font-semibold">Sample texts (click to load)</div>
          <div className="space-y-2 max-h-64 overflow-auto">
            {['train','val','test'].map(k=> (
              <div key={k} className="mb-2">
                <div className="text-sm font-medium">{k.toUpperCase()}</div>
                {samples[k] && (showAllTextSamples ? samples[k] : samples[k].slice(0,5)).map((s,idx)=>(
                  <motion.div key={idx} whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }} className="text-sm p-2 rounded hover:bg-gray-100 cursor-pointer" onClick={()=>useSample(s)}>{s.slice(0,120)}</motion.div>
                ))}
                {samples[k] && samples[k].length > 5 && <div className="mt-1 text-xs text-blue-600 cursor-pointer" onClick={()=>setShowAllTextSamples(v=>!v)}>{showAllTextSamples ? 'Show fewer' : `Show all ${samples[k].length}`}</div>}
              </div>
            ))}
          </div>
        </div>
      </div>
      <button onClick={onSubmit} disabled={loading} className="mt-2 px-3 py-1 bg-indigo-600 text-white">Analyze Mood from Text</button>
      {loading && <div className="mt-2 text-sm text-gray-600">Analyzing...</div>}
      {error && <div className="mt-2 text-sm text-red-600">Error: {typeof error === 'string' ? error : JSON.stringify(error)}</div>}
      {result && (
        <div className="mt-4 bg-gray-100 p-3 rounded">
          <div className="font-medium">Detected mood: <span className="font-semibold">{result.mood}</span></div>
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
