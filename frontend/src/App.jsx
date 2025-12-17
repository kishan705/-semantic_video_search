import { useState, useRef, useEffect } from 'react'
import './App.css'

function App() {
  const [query, setQuery] = useState("")
  const [messages, setMessages] = useState([
    { 
      role: 'bot', 
      text: "Hello! I am watching the Game of Thrones video. Ask me to find something! (e.g., 'Show me Jon Snow' or 'Dragons')" 
    }
  ])
  const [loading, setLoading] = useState(false)
  const videoRef = useRef(null)
  const chatEndRef = useRef(null)

  // Auto-scroll to latest message
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages])

  const handleSearch = async () => {
    if (!query.trim()) return;

    const userText = query;
    setMessages(prev => [...prev, { role: 'user', text: userText }])
    setQuery("")
    setLoading(true)

    try {
      const response = await fetch(`http://127.0.0.1:8000/search?query=${userText}`);
      const data = await response.json();
      
      if (data.results.length > 0) {
        setMessages(prev => [...prev, { 
          role: 'bot', 
          text: `I found ${data.results.length} matches for "${userText}":`, 
          results: data.results 
        }])
      } else {
        setMessages(prev => [...prev, { role: 'bot', text: "I couldn't find anything matching that. Try a different description!" }])
      }

    } catch (error) {
      setMessages(prev => [...prev, { role: 'bot', text: "Error: Backend is offline." }])
    } finally {
      setLoading(false)
    }
  }

  const seekTo = (seconds) => {
    if (videoRef.current) {
      videoRef.current.currentTime = seconds;
      videoRef.current.pause();
    }
  }

  const formatTime = (seconds) => {
    const min = Math.floor(seconds / 60);
    const sec = Math.floor(seconds % 60);
    return `${min}:${sec < 10 ? '0' : ''}${sec}`;
  }

  return (
    <div className="app-container">
      
      {/* 1. TOP HEADER (Moved from video section) */}
      <header className="top-bar">
        <h1>ChronoSearch AI 🦇</h1>
      </header>

      {/* 2. MAIN CONTENT SPLIT */}
      <div className="main-content">
        
        {/* LEFT: Video Player */}
        <div className="video-section">
          <div className="video-wrapper">
            <video 
              ref={videoRef} 
              controls 
              src="http://127.0.0.1:8000/videos/sample.mp4"
            >
              Your browser does not support the video tag.
            </video>
          </div>
          <div className="video-info">
            <h2>Game of Thrones</h2>
            <p>Official Trailer (HBO)</p>
          </div>
        </div>

        {/* RIGHT: Chat Interface */}
        <div className="chat-section">
          
          <div className="messages-list">
            {messages.map((msg, index) => (
              <div key={index} className={`message ${msg.role}`}>
                <div className="message-bubble">
                  <p>{msg.text}</p>
                  
                  {msg.results && (
                    <div className="timestamp-grid">
                      {msg.results.map((res, i) => (
                        <button 
                          key={i} 
                          className="timestamp-btn"
                          onClick={() => seekTo(res.timestamp)}
                        >
                          ▶ {formatTime(res.timestamp)}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
            {loading && <div className="message bot"><div className="message-bubble">Thinking... 🧠</div></div>}
            <div ref={chatEndRef} />
          </div>

          <div className="input-area">
            <input 
              type="text" 
              placeholder="Ask the AI..." 
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
              disabled={loading}
            />
            <button onClick={handleSearch} disabled={loading}>
              ➤
            </button>
          </div>

        </div>
      </div>
    </div>
  )
}

export default App