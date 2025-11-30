import React, { useState } from 'react'
import NavBar from './components/NavBar'
import Live from './pages/Live'
import ImagePage from './pages/ImagePage'
import AudioPage from './pages/AudioPage'
import TextPage from './pages/TextPage'
import { AnimatePresence, motion } from 'framer-motion'

const pageVariants = {
  initial: { opacity: 0, y: 8 },
  enter: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: -8 }
}

export default function App(){
  const [route, setRoute] = useState('live')
  return (
    <div className="min-h-screen">
      <NavBar route={route} setRoute={setRoute} />
      <main className="p-6">
        <AnimatePresence mode="wait">
          <motion.div key={route} initial="initial" animate="enter" exit="exit" variants={pageVariants} transition={{ duration: 0.35 }}>
            {route === 'live' && <Live />}
            {route === 'image' && <ImagePage />}
            {route === 'audio' && <AudioPage />}
            {route === 'text' && <TextPage />}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  )
}
