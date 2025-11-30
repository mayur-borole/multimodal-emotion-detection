import React, { useEffect, useState } from 'react'
import { motion } from 'framer-motion'

export default function NavBar({route, setRoute}){
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem('theme') || 'light' } catch { return 'light' }
  })

  useEffect(()=>{
    const root = document.documentElement
    if(theme === 'dark'){
      root.classList.add('dark')
    }else{
      root.classList.remove('dark')
    }
    try { localStorage.setItem('theme', theme) } catch {}
  }, [theme])

  const toggleTheme = ()=> setTheme(t => t === 'dark' ? 'light' : 'dark')

  return (
    <header className="bg-white dark:bg-gray-900 shadow">
      <div className="max-w-6xl mx-auto px-4 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-4">
          <div className="text-2xl font-bold text-gray-900 dark:text-white">AI Avatar MMSA</div>
          <nav className="space-x-2">
            <motion.button whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.98 }} onClick={()=>setRoute('live')} className={`px-3 py-1 rounded ${route==='live'?'bg-indigo-600 text-white':'text-gray-600 dark:text-gray-300'}`}>Live</motion.button>
            <motion.button whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.98 }} onClick={()=>setRoute('image')} className={`px-3 py-1 rounded ${route==='image'?'bg-indigo-600 text-white':'text-gray-600 dark:text-gray-300'}`}>Image</motion.button>
            <motion.button whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.98 }} onClick={()=>setRoute('audio')} className={`px-3 py-1 rounded ${route==='audio'?'bg-indigo-600 text-white':'text-gray-600 dark:text-gray-300'}`}>Audio</motion.button>
            <motion.button whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.98 }} onClick={()=>setRoute('text')} className={`px-3 py-1 rounded ${route==='text'?'bg-indigo-600 text-white':'text-gray-600 dark:text-gray-300'}`}>Text</motion.button>
          </nav>
        </div>
        <div>
          <button onClick={toggleTheme} className="px-3 py-1 bg-gray-200 dark:bg-gray-700 rounded">
            {theme === 'dark' ? 'Light' : 'Dark'}
          </button>
        </div>
      </div>
    </header>
  )
}
