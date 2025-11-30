import React, { useRef, useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import { WS_BASE_URL } from '../api'

function Avatar({ mood }){
  const map = {
    positive: '😊',
    negative: '😔',
    neutral: '😐'
  }
  const emoji = map[mood] || '🙂'
  return (
    <motion.div
      className="text-6xl"
      animate={{ scale: [1, 1.08, 1] }}
      transition={{ duration: 1.2, repeat: Infinity }}
    >
      {emoji}
    </motion.div>
  )
}

export default function Live(){
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const [running, setRunning] = useState(false)
  const [wsState, setWsState] = useState(null)
  const wsRef = useRef(null)
  const [result, setResult] = useState(null)
  const intervalRef = useRef(null)
  const [connecting, setConnecting] = useState(false)
  const backoffRef = useRef(1000)

  useEffect(()=>{
    return ()=>{ stopAll() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function stopAll(){
    stopStream()
    stopMic()
    if(wsRef.current){ try{ wsRef.current.close() }catch{} wsRef.current = null }
  }

  // websocket connect with exponential backoff
  function connectWebSocket(){
    if(wsRef.current && (wsRef.current.readyState === WebSocket.OPEN || wsRef.current.readyState === WebSocket.CONNECTING)) return
    setConnecting(true)
    // Build websocket URL from configured `WS_BASE_URL`.
    // Accept either ws://, wss:// or http(s) and normalize to ws(s).
    let base = WS_BASE_URL || 'ws://127.0.0.1:8000'
    if (!base.match(/^wss?:\/\//)) {
      // convert http(s) to ws(s)
      base = base.replace(/^https?:\/\//, (m) => m === 'https://' ? 'wss://' : 'ws://')
    }
    // ensure no trailing slash
    base = base.replace(/\/$/, '')
    const socketUrl = `${base}/api/predict-live`
    console.debug('Connecting websocket to', socketUrl)
    const socket = new WebSocket(socketUrl)
    wsRef.current = socket
    socket.onopen = ()=>{
      console.log('ws open')
      setWsState(socket)
      setConnecting(false)
      backoffRef.current = 1000
    }
    socket.onmessage = (ev)=>{
      try{ const data = JSON.parse(ev.data); setResult(data) }catch(e){ console.error('ws msg parse', e) }
    }
    socket.onclose = (ev)=>{
      console.log('ws closed', ev)
      // surface a simple textual state to the UI for debugging
      setResult(prev => ({...prev, _ws_error: `closed code=${ev.code} wasClean=${ev.wasClean}`}))
      setWsState(null)
      setConnecting(false)
      // cleanup mic if any
      stopMic()
      // attempt reconnect with backoff if running
      const backoff = backoffRef.current
      backoffRef.current = Math.min(backoff * 1.8, 30000)
      setTimeout(()=>{ if(running) connectWebSocket() }, backoff)
    }
    socket.onerror = (e)=>{
      console.error('ws err', e)
      // attach error to visible result for quick diagnostics
      setResult(prev => ({...prev, _ws_error: (e && e.message) || 'socket error'}))
      try{ socket.close() }catch{}
    }
  }

  const startStream = async ()=>{
    try{
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      if(videoRef.current){ videoRef.current.srcObject = stream; await videoRef.current.play() }
      connectWebSocket()

      // send frames periodically
      intervalRef.current = setInterval(()=>{
        const socket = wsRef.current
        if(!videoRef.current || !canvasRef.current || !socket || socket.readyState !== WebSocket.OPEN) return
        const w = 320; const h = 240
        const ctx = canvasRef.current.getContext('2d')
        canvasRef.current.width = w; canvasRef.current.height = h
        ctx.drawImage(videoRef.current, 0, 0, w, h)
        const dataUrl = canvasRef.current.toDataURL('image/jpeg', 0.7)
        const b64 = dataUrl.split(',')[1]
        try{ socket.send(JSON.stringify({ type: 'image', data: b64 })) }catch(e){ console.warn('ws send failed', e) }
      }, 1000)

      setRunning(true)
    }catch(e){ console.error('start failed', e); alert('Unable to access webcam: ' + e.message) }
  }

  const stopStream = ()=>{
    if(intervalRef.current){ clearInterval(intervalRef.current); intervalRef.current = null }
    if(videoRef.current && videoRef.current.srcObject){ const tracks = videoRef.current.srcObject.getTracks(); tracks.forEach(t=>t.stop()); videoRef.current.srcObject = null }
    if(wsRef.current){ try{ wsRef.current.close() }catch(e){} wsRef.current = null; setWsState(null) }
    setRunning(false)
  }

  // microphone capture via MediaRecorder; send audio blobs to websocket as base64
  const startMic = async ()=>{
    const socket = wsRef.current
    if(!socket || socket.readyState !== WebSocket.OPEN){ alert('Start webcam first to open websocket connection'); return }
    try{
      const micStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false })
      const recorder = new MediaRecorder(micStream)
      recorder.ondataavailable = (e)=>{
        const reader = new FileReader()
        reader.onload = ()=>{
          const b64 = reader.result.split(',')[1]
          try{ socket.send(JSON.stringify({ type: 'audio', data: b64 })) }catch(e){ console.warn('ws send audio failed', e) }
        }
        reader.readAsDataURL(e.data)
      }
      recorder.start(2000) // emit every 2s
      socket._micRecorder = recorder
      socket._micStream = micStream
    }catch(e){ console.error('mic start failed', e); alert('Unable to access microphone: ' + e.message) }
  }

  const stopMic = ()=>{
    const socket = wsRef.current
    if(socket && socket._micRecorder){ try{ socket._micRecorder.stop() }catch{} socket._micRecorder = null }
    if(socket && socket._micStream){ try{ socket._micStream.getTracks().forEach(t=>t.stop()) }catch{} socket._micStream = null }
  }

  // Capture and send a single frame over the websocket
  const sendSingleFrame = ()=>{
    const socket = wsRef.current
    if(!videoRef.current || !canvasRef.current || !socket || socket.readyState !== WebSocket.OPEN) return
    const w = 320; const h = 240
    const ctx = canvasRef.current.getContext('2d')
    canvasRef.current.width = w; canvasRef.current.height = h
    ctx.drawImage(videoRef.current, 0, 0, w, h)
    const dataUrl = canvasRef.current.toDataURL('image/jpeg', 0.7)
    const b64 = dataUrl.split(',')[1]
    try{ socket.send(JSON.stringify({ type: 'image', data: b64 })) }catch(e){ console.warn('ws send failed', e) }
  }

  return (
    <section>
      <h2 className="text-xl font-semibold mb-4">Live Detection</h2>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="border rounded p-4">
          <div className="mb-2">Webcam</div>
          <motion.video ref={videoRef} className="w-full rounded bg-black" playsInline muted
            animate={{ opacity: running ? 1 : 0.25, scale: running ? 1 : 0.98 }}
            transition={{ duration: 0.5 }}
          />
          <canvas ref={canvasRef} style={{ display: 'none' }} />
          <div className="mt-3 space-x-2">
            {!running && <button onClick={startStream} className="px-3 py-1 bg-green-600 text-white">Start</button>}
            {running && <button onClick={stopStream} className="px-3 py-1 bg-red-600 text-white">Stop</button>}
            <button onClick={async ()=>{
              // One-shot detect: capture one frame and send over websocket
              if(!videoRef.current || !canvasRef.current) return
              if(!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN){ connectWebSocket(); setTimeout(()=>sendSingleFrame(), 800); return }
              sendSingleFrame()
            }} className="ml-2 px-3 py-1 bg-indigo-500 text-white">Detect Now</button>
          </div>
          <div className="mt-2 text-sm text-gray-600">{connecting ? 'Connecting to server...' : (wsRef.current ? 'Connected' : 'Disconnected')}</div>
        </div>

        <div className="border rounded p-4 flex flex-col items-center justify-center">
          <div className="mb-4">
            <Avatar mood={result?.mood} />
          </div>
          <div className="text-lg font-medium">{result ? `Mood: ${result.mood} ` : 'No data yet'}</div>
          {result?.suggestions && (
            <div className="mt-2 text-sm text-gray-600">
              <div className="font-medium">Suggestions:</div>
              <ul className="list-disc pl-5 text-sm mt-1">
                {result.suggestions.map((s,i)=>(<li key={i}>{s}</li>))}
              </ul>
            </div>
          )}
          {result && <pre className="mt-4 bg-gray-100 p-2 rounded text-sm">{JSON.stringify(result, null, 2)}</pre>}
        </div>
      </div>
    </section>
  )
}
