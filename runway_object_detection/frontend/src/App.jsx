import React, { useState, useEffect, useRef } from 'react';
import './App.css';

function App() {
  const [image, setImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [annotatedImage, setAnnotatedImage] = useState(null);
  const [boxes, setBoxes] = useState([]);
  const [stats, setStats] = useState({ count: 0, speed: { preprocess: 0, inference: 0, postprocess: 0 } });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [viewMode, setViewMode] = useState('annotated'); // 'annotated' | 'original'
  const [systemStatus, setSystemStatus] = useState('checking'); // 'checking' | 'online' | 'offline'
  const [modelNames, setModelNames] = useState({});
  const [dragActive, setDragActive] = useState(false);
  
  const fileInputRef = useRef(null);

  // Check backend and model health status on load
  useEffect(() => {
    const checkSystemHealth = async () => {
      try {
        const response = await fetch('/api/health');
        if (response.ok) {
          const data = await response.json();
          if (data.status === 'healthy') {
            setSystemStatus('online');
            setModelNames(data.model_names || {});
          } else {
            setSystemStatus('offline');
            setError(`Backend reported degraded status: ${data.error || 'Unknown error'}`);
          }
        } else {
          setSystemStatus('offline');
        }
      } catch (err) {
        setSystemStatus('offline');
        console.error('Failed to connect to backend:', err);
      }
    };

    checkSystemHealth();
    // Poll system health every 15 seconds
    const interval = setInterval(checkSystemHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      if (file.type.startsWith('image/')) {
        processFile(file);
      } else {
        setError('Please drop an image file (PNG, JPG, JPEG).');
      }
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = (file) => {
    setImage(file);
    setPreviewUrl(URL.createObjectURL(file));
    setAnnotatedImage(null);
    setBoxes([]);
    setError(null);
  };

  const triggerFileInput = () => {
    fileInputRef.current.click();
  };

  const handleSubmit = async () => {
    if (!image) return;
    setLoading(true);
    setError(null);
    
    const formData = new FormData();
    formData.append('file', image);

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Inference failed on the server.');
      }

      const data = await response.json();
      setAnnotatedImage(data.annotated_image);
      setBoxes(data.boxes);
      setStats({
        count: data.count,
        speed: data.speed
      });
      setViewMode('annotated');
    } catch (err) {
      setError(err.message || 'Failed to complete runway object detection.');
    } finally {
      setLoading(false);
    }
  };

  const resetScanner = () => {
    setImage(null);
    setPreviewUrl(null);
    setAnnotatedImage(null);
    setBoxes([]);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  return (
    <div className="app-container">
      {/* Header Section */}
      <header className="header">
        <div className="brand">
          <div className="brand-text">
            <h1>Runway FOD Scanner</h1>
            <p>Foreign Object Debris Detection Suite</p>
          </div>
        </div>
        
        <div className="system-status">
          <span className={`status-dot ${systemStatus}`}></span>
          <span>
            {systemStatus === 'checking' && 'Checking System...'}
            {systemStatus === 'online' && 'Model Engine Online'}
            {systemStatus === 'offline' && 'Model Engine Offline'}
          </span>
        </div>
      </header>

      {/* Error Banner */}
      {error && (
        <div className="error-banner">
          <div className="error-msg">⚠️ {error}</div>
          <button className="error-close" onClick={() => setError(null)}>×</button>
        </div>
      )}

      {/* Main UI Layout */}
      <div className="dashboard-grid">
        
        {/* Left Column Controls */}
        <div className="glass-panel controls-panel">
          <div>
            <h2 className="panel-title">Scanner Control</h2>
            <div className="upload-container" onDragEnter={handleDrag}>
              <div 
                className={`upload-zone ${dragActive ? 'drag-active' : ''}`}
                onClick={triggerFileInput}
                onDragOver={handleDrag}
                onDragLeave={handleDrag}
                onDrop={handleDrop}
              >
                <input 
                  ref={fileInputRef}
                  type="file" 
                  className="file-input" 
                  accept="image/*"
                  onChange={handleFileChange}
                />
                <span className="upload-icon">📥</span>
                {image ? (
                  <div>
                    <p>Image selected</p>
                    <span style={{ wordBreak: 'break-all' }}>{image.name}</span>
                  </div>
                ) : (
                  <div>
                    <p>Drag & drop runway image</p>
                    <span>or click to browse local files</span>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Action Buttons */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <button 
              className="btn btn-primary" 
              onClick={handleSubmit} 
              disabled={!image || loading || systemStatus === 'offline'}
            >
              {loading ? 'Processing Image...' : '⚡ Scan Runway'}
            </button>
            
            {image && (
              <button className="btn btn-secondary" onClick={resetScanner} disabled={loading}>
                Reset Scanner
              </button>
            )}
          </div>

          {/* Detection Stats Dashboard */}
          {annotatedImage && (
            <div>
              <h2 className="panel-title">Scan Metrics</h2>
              <div className="stats-container">
                <div className="stat-card">
                  <span className="stat-label">FOD Detections</span>
                  <span className={`stat-val ${stats.count > 0 ? 'alert' : 'safe'}`}>
                    {stats.count} {stats.count === 1 ? 'Object' : 'Objects'}
                  </span>
                </div>
                
                <div className="stat-card">
                  <span className="stat-label">Inference Speed</span>
                  <span className="stat-val" style={{ fontSize: '1.4rem' }}>
                    {stats.speed.inference} <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>ms</span>
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right Column Viewer */}
        <div className="glass-panel viewer-panel">
          <div className="viewer-header">
            <h2 className="panel-title">Visual Feed</h2>
            
            {annotatedImage && (
              <div className="toggle-group">
                <button 
                  className={`toggle-btn ${viewMode === 'annotated' ? 'active' : ''}`}
                  onClick={() => setViewMode('annotated')}
                >
                  Annotated Scan
                </button>
                <button 
                  className={`toggle-btn ${viewMode === 'original' ? 'active' : ''}`}
                  onClick={() => setViewMode('original')}
                >
                  Original Image
                </button>
              </div>
            )}
          </div>

          {/* Main Visual feed panel */}
          <div className="viewport">
            {loading && (
              <div className="loading-overlay">
                <div className="spinner"></div>
                <div className="loading-text">Analyzing runway surfaces for FOD...</div>
              </div>
            )}
            
            {annotatedImage ? (
              <img 
                src={viewMode === 'annotated' ? annotatedImage : previewUrl} 
                alt="Runway scan result" 
                className="preview-img"
              />
            ) : previewUrl ? (
              <img 
                src={previewUrl} 
                alt="Selected runway feed" 
                className="preview-img"
              />
            ) : (
              <div className="empty-viewport">
                <span className="empty-viewport-icon">🛰️</span>
                <h3>No Live Feed</h3>
                <p>Upload or drag a runway image into the scanner panel on the left to initialize AI object detection.</p>
              </div>
            )}
          </div>

          {/* Details Table for Bounding Boxes */}
          {annotatedImage && boxes.length > 0 && (
            <div className="results-panel">
              <h3 className="panel-title" style={{ fontSize: '1.1rem' }}>Detected Objects Detail</h3>
              <div className="results-table-container">
                <table className="results-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Class</th>
                      <th>Confidence</th>
                      <th>Coordinates [x1, y1, x2, y2]</th>
                    </tr>
                  </thead>
                  <tbody>
                    {boxes.map((box, idx) => (
                      <tr key={idx}>
                        <td className="mono">{idx + 1}</td>
                        <td>
                          <span className="tag-fod">{box.class_name}</span>
                        </td>
                        <td>
                          <div className="conf-cell">
                            <span className="mono">{(box.confidence * 100).toFixed(1)}%</span>
                            <div className="conf-bar-bg">
                              <div 
                                className="conf-bar-fill" 
                                style={{ width: `${box.confidence * 100}%` }}
                              ></div>
                            </div>
                          </div>
                        </td>
                        <td className="mono" style={{ fontSize: '0.8rem' }}>
                          [{box.bbox.join(', ')}]
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {annotatedImage && boxes.length === 0 && (
            <div style={{ marginTop: '1rem', padding: '1rem', background: 'rgba(16, 185, 129, 0.05)', borderRadius: '8px', border: '1px solid rgba(16, 185, 129, 0.2)', color: 'var(--success)' }}>
              ✅ <strong>No Foreign Object Debris Detected.</strong> Runway surface appears clear based on model parameters.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
