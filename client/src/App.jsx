import React, { useState, useRef } from 'react';

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [claimAmount, setClaimAmount] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef(null);

  const handleImageChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') setDragActive(true);
    else if (e.type === 'dragleave') setDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!image || !claimAmount) {
      setError('Please provide both an image and a claim amount.');
      return;
    }
    setError(null);
    setLoading(true);
    setResult(null);

    const formData = new FormData();
    formData.append('file', image);
    formData.append('claim_amount', claimAmount);

    try {
      const response = await fetch('http://localhost:8000/process-claim', {
        method: 'POST',
        body: formData,
      });
      if (!response.ok) {
        const errData = await response.json().catch(() => null);
        throw new Error(errData?.detail || 'Failed to process claim');
      }
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const getProbColor = (p) => {
    if (p >= 0.7) return 'from-emerald-500 to-emerald-400';
    if (p >= 0.4) return 'from-amber-500 to-yellow-400';
    return 'from-rose-500 to-red-400';
  };

  const getProbLabel = (p) => {
    if (p >= 0.7) return 'High Approval';
    if (p >= 0.4) return 'Moderate';
    return 'Low Approval';
  };

  const getSeverityStyle = (sev) => {
    if (sev === 'Major Damage') return 'bg-rose-500/15 border-rose-500/30 text-rose-400';
    if (sev === 'Minor Damage') return 'bg-amber-500/15 border-amber-500/30 text-amber-400';
    return 'bg-emerald-500/15 border-emerald-500/30 text-emerald-400';
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-4 sm:p-8">
      <div className="w-full max-w-4xl">

        {/* Header */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-400 text-xs font-medium tracking-wide mb-4">
            <svg className="w-3.5 h-3.5" fill="currentColor" viewBox="0 0 20 20"><path d="M10 2a8 8 0 100 16 8 8 0 000-16zm1 11H9v-2h2v2zm0-4H9V5h2v4z"/></svg>
            YOLO PART DETECTION · MASK R-CNN SEGMENTATION · HYBRID AI
          </div>
          <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight bg-gradient-to-r from-blue-400 via-cyan-400 to-emerald-400 bg-clip-text text-transparent">
            AI Claim Assessor
          </h1>
          <p className="text-slate-400 mt-2 text-sm sm:text-base max-w-lg mx-auto">
            Upload a vehicle damage image to identify specific damaged parts (Bonnet, Bumper, Door…) and receive an AI-powered claim approval probability.
          </p>
        </div>

        {/* Main Card */}
        <div className="glass-card p-6 sm:p-8">
          <form onSubmit={handleSubmit} className="space-y-6">

            {/* Upload zone */}
            <div>
              <label className="block text-sm font-semibold text-slate-300 mb-2">Damage Image</label>
              <div
                className={`drop-zone flex flex-col items-center justify-center w-full h-52 sm:h-60 transition-all ${dragActive ? 'border-blue-400 bg-blue-500/5' : ''}`}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
                onClick={() => inputRef.current?.click()}
              >
                {preview ? (
                  <img src={preview} alt="Preview" className="max-h-full max-w-full object-contain rounded-lg p-2" />
                ) : (
                  <div className="flex flex-col items-center gap-3 text-slate-400">
                    <div className="w-12 h-12 rounded-xl bg-blue-500/10 border border-blue-500/20 flex items-center justify-center">
                      <svg className="w-6 h-6 text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 16v-8m-4 4l4-4 4 4M6.827 19.174A4.5 4.5 0 1110.5 12h1a4 4 0 11-4.673 7.174z" />
                      </svg>
                    </div>
                    <div className="text-center">
                      <p className="text-sm font-medium text-slate-300">Drop image here or <span className="text-blue-400">browse</span></p>
                      <p className="text-xs text-slate-500 mt-1">JPG, PNG up to 10MB</p>
                    </div>
                  </div>
                )}
                <input ref={inputRef} type="file" className="hidden" accept="image/*" onChange={handleImageChange} />
              </div>
            </div>

            {/* Claim amount */}
            <div>
              <label className="block text-sm font-semibold text-slate-300 mb-2">Claim Amount ($)</label>
              <input
                type="number"
                className="input-glass"
                placeholder="e.g. 5000"
                value={claimAmount}
                onChange={(e) => setClaimAmount(e.target.value)}
                min="0"
                step="100"
                required
              />
            </div>

            {/* Error */}
            {error && (
              <div className="flex items-center gap-2 text-rose-400 text-sm bg-rose-500/10 border border-rose-500/20 rounded-lg px-4 py-2.5">
                <svg className="w-4 h-4 shrink-0" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
                {error}
              </div>
            )}

            {/* Submit */}
            <button type="submit" disabled={loading} className="btn-primary w-full">
              {loading ? (
                <span className="flex items-center justify-center gap-3">
                  <div className="pulse-loader"><span></span><span></span><span></span></div>
                  Analyzing Damage…
                </span>
              ) : 'Assess Claim'}
            </button>
          </form>

          {/* Results */}
          {result && (
            <div className="mt-8 space-y-6 fade-in">

              <div className="h-px bg-gradient-to-r from-transparent via-slate-600/50 to-transparent" />

              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <svg className="w-5 h-5 text-emerald-400" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd"/></svg>
                Assessment Complete
              </h2>

              {/* Stats row */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="stat-badge">
                  <p className="text-xs text-slate-400 mb-1">Claim</p>
                  <p className="text-lg font-bold text-white">${Number(result.claim_amount).toLocaleString()}</p>
                </div>
                <div className="stat-badge">
                  <p className="text-xs text-slate-400 mb-1">Parts Found</p>
                  <p className="text-lg font-bold text-cyan-400">{result.detected_parts?.length || 0}</p>
                </div>
                <div className="stat-badge">
                  <p className="text-xs text-slate-400 mb-1">Severity</p>
                  <p className={`text-sm font-bold px-2 py-0.5 rounded-md border inline-block mt-0.5 ${getSeverityStyle(result.severity)}`}>
                    {result.severity || 'N/A'}
                  </p>
                </div>
                <div className="stat-badge">
                  <p className="text-xs text-slate-400 mb-1">Verdict</p>
                  <p className={`text-lg font-bold ${result.approval_probability >= 0.7 ? 'text-emerald-400' : result.approval_probability >= 0.4 ? 'text-amber-400' : 'text-rose-400'}`}>
                    {getProbLabel(result.approval_probability)}
                  </p>
                </div>
              </div>

              {/* Approval bar */}
              <div>
                <div className="flex justify-between mb-2">
                  <span className="text-sm font-medium text-slate-300">Approval Probability</span>
                  <span className="text-sm font-bold text-blue-400">{(result.approval_probability * 100).toFixed(1)}%</span>
                </div>
                <div className="progress-track">
                  <div
                    className={`progress-fill bg-gradient-to-r ${getProbColor(result.approval_probability)}`}
                    style={{ width: `${result.approval_probability * 100}%` }}
                  />
                </div>
              </div>

              {/* Damaged parts */}
              {result.damaged_parts && result.damaged_parts.length > 0 && (
                <div>
                  <h3 className="text-sm font-semibold text-rose-300 mb-2 flex items-center gap-1.5">
                    <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
                    Damaged Components
                  </h3>
                  <div className="flex flex-wrap gap-2">
                    {result.damaged_parts.map((part, idx) => (
                      <span key={idx} className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-rose-500/10 border border-rose-500/25 text-rose-300 text-xs font-semibold">
                        <span className="w-1.5 h-1.5 rounded-full bg-rose-400 animate-pulse"></span>
                        {part}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* All detected parts */}
              {result.detected_parts && result.detected_parts.length > 0 && (
                <div>
                  <h3 className="text-sm font-semibold text-slate-300 mb-2">All Detected Parts</h3>
                  <div className="flex flex-wrap gap-2">
                    {result.detected_parts.map((part, idx) => {
                      const isDamaged = part.startsWith('🔴');
                      return (
                        <span
                          key={idx}
                          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium border ${
                            isDamaged
                              ? 'bg-rose-500/10 border-rose-500/25 text-rose-300'
                              : 'bg-emerald-500/10 border-emerald-500/25 text-emerald-300'
                          }`}
                        >
                          {part}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Masked image */}
              {result.masked_image && (
                <div>
                  <h3 className="text-sm font-semibold text-slate-300 mb-2">Hybrid Detection Output</h3>
                  <p className="text-xs text-slate-500 mb-2">
                    Red overlay = Mask R-CNN segmentation · Colored boxes = YOLOv8 part detection · Red boxes = Damaged parts
                  </p>
                  <div className="rounded-xl overflow-hidden border border-slate-700/50">
                    <img src={result.masked_image} alt="Hybrid detection output" className="w-full" />
                  </div>
                </div>
              )}

            </div>
          )}
        </div>

        {/* Footer */}
        <p className="text-center text-xs text-slate-600 mt-6">
          YOLOv8 Part Detector · Mask R-CNN (ResNet-50 FPN V2) · Random Forest Fraud Classifier · FastAPI
        </p>

      </div>
    </div>
  );
}

export default App;
