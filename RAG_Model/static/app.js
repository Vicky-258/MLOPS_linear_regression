document.addEventListener('DOMContentLoaded', () => {
    // State management
    let currentQueryId = null;
    let currentFeedback = null;

    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const fileNameText = document.getElementById('file-name-text');
    const selectedFileInfo = document.getElementById('selected-file-info');
    const removeFileBtn = document.getElementById('remove-file-btn');
    const dropZoneText = dropZone.querySelector('.drop-zone-text');

    const ingestionForm = document.getElementById('ingestion-form');
    const ingestSubmitBtn = document.getElementById('ingest-submit-btn');
    const ingestStatus = document.getElementById('ingest-status');
    const chunkSizeInput = document.getElementById('chunk-size');
    const chunkOverlapInput = document.getElementById('chunk-overlap');

    const queryForm = document.getElementById('query-form');
    const queryInput = document.getElementById('query-input');
    const topKSelect = document.getElementById('top-k');
    const querySubmitBtn = document.getElementById('query-submit-btn');

    const responsePlaceholder = document.getElementById('response-placeholder');
    const responseContent = document.getElementById('response-content');
    const generatedAnswer = document.getElementById('generated-answer');
    const sourcesList = document.getElementById('sources-list');
    const feedbackContainer = document.getElementById('feedback-container');
    const feedbackUpBtn = document.getElementById('feedback-up-btn');
    const feedbackDownBtn = document.getElementById('feedback-down-btn');

    const latencyEmbed = document.getElementById('latency-embed');
    const latencyRetrieve = document.getElementById('latency-retrieve');
    const latencyGenerate = document.getElementById('latency-generate');
    const latencyTotal = document.getElementById('latency-total');

    const statChunks = document.getElementById('stat-chunks');
    const statDocs = document.getElementById('stat-docs');
    const statLatency = document.getElementById('stat-latency');
    const statFeedback = document.getElementById('stat-feedback');

    const runsTableBody = document.getElementById('runs-table-body');
    const clearDbBtn = document.getElementById('clear-db-btn');

    // Drag and Drop File Handlers
    fileInput.addEventListener('change', handleFileSelect);

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    ['dragleave', 'dragend'].forEach(type => {
        dropZone.addEventListener(type, () => {
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            handleFileSelect();
        }
    });

    removeFileBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearFileSelection();
    });

    function handleFileSelect() {
        if (fileInput.files.length) {
            const file = fileInput.files[0];
            fileNameText.textContent = file.name;
            dropZoneText.style.display = 'none';
            selectedFileInfo.style.display = 'flex';
        }
    }

    function clearFileSelection() {
        fileInput.value = '';
        fileNameText.textContent = '';
        dropZoneText.style.display = 'flex';
        selectedFileInfo.style.display = 'none';
    }

    // Ingest Form Submit
    ingestionForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!fileInput.files.length) {
            showIngestStatus('Please select a file to upload.', 'error');
            return;
        }

        setBtnLoading(ingestSubmitBtn, true);
        showIngestStatus('', '');

        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        formData.append('chunk_size', chunkSizeInput.value);
        formData.append('chunk_overlap', chunkOverlapInput.value);

        try {
            const response = await fetch('/api/ingest', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();
            if (response.ok) {
                showIngestStatus(`Success: ${result.filename} ingested into ${result.chunks_count} chunks in ${result.latency_seconds.toFixed(3)}s!`, 'success');
                clearFileSelection();
                refreshStatsAndRuns();
            } else {
                showIngestStatus(result.error || 'Ingestion failed.', 'error');
            }
        } catch (error) {
            showIngestStatus('Connection error. Server may be down.', 'error');
        } finally {
            setBtnLoading(ingestSubmitBtn, false);
        }
    });

    // Query Form Submit
    queryForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const queryText = queryInput.value.trim();
        const topK = parseInt(topKSelect.value);

        if (!queryText) return;

        setBtnLoading(querySubmitBtn, true);
        
        // Clear previous response feedback state
        currentQueryId = null;
        currentFeedback = null;
        feedbackUpBtn.classList.remove('active');
        feedbackDownBtn.classList.remove('active');
        feedbackContainer.style.display = 'none';

        try {
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: queryText, top_k: topK })
            });

            const result = await response.json();
            if (response.ok) {
                currentQueryId = result.query_id;
                
                // Show content and hide placeholder
                responsePlaceholder.style.display = 'none';
                responseContent.style.display = 'flex';
                feedbackContainer.style.display = 'flex';

                // Fill Answer
                generatedAnswer.textContent = result.answer;

                // Fill Latency details (formatted in ms)
                latencyEmbed.textContent = `${(result.latency.embed * 1000).toFixed(1)}ms`;
                latencyRetrieve.textContent = `${(result.latency.retrieve * 1000).toFixed(1)}ms`;
                latencyGenerate.textContent = `${(result.latency.generate * 1000).toFixed(1)}ms`;
                latencyTotal.textContent = `${(result.latency.total * 1000).toFixed(1)}ms`;

                // Fill Retrieved Chunks
                sourcesList.innerHTML = '';
                if (result.search_results && result.search_results.length > 0) {
                    result.search_results.forEach((res, i) => {
                        const scorePct = Math.round(res.score * 100);
                        const sourceItem = document.createElement('div');
                        sourceItem.className = 'source-item';
                        sourceItem.innerHTML = `
                            <div class="source-meta">
                                <span class="source-title">Chunk ${res.document.metadata.chunk_index + 1} - ${res.document.metadata.source}</span>
                                <div class="source-score-bar-container">
                                    <span class="score-text">${scorePct}% Match</span>
                                    <div class="score-bar">
                                        <div class="score-bar-fill" style="width: ${scorePct}%"></div>
                                    </div>
                                </div>
                            </div>
                            <p class="source-text">"... ${escapeHtml(res.document.text)} ..."</p>
                        `;
                        sourcesList.appendChild(sourceItem);
                    });
                } else {
                    sourcesList.innerHTML = '<p class="text-muted">No chunks retrieved.</p>';
                }

                refreshStatsAndRuns();
            } else {
                alert(result.error || 'Query failed.');
            }
        } catch (error) {
            alert('Connection error. Server may be down.');
        } finally {
            setBtnLoading(querySubmitBtn, false);
        }
    });

    // Feedback Handlers
    feedbackUpBtn.addEventListener('click', () => handleFeedback('up'));
    feedbackDownBtn.addEventListener('click', () => handleFeedback('down'));

    async function handleFeedback(type) {
        if (!currentQueryId) return;

        // Toggle state
        if (currentFeedback === type) {
            // Already active, noop or untoggle (we will keep it simple and just send it again)
            return;
        }

        try {
            const response = await fetch('/api/feedback', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query_id: currentQueryId, feedback: type })
            });

            if (response.ok) {
                currentFeedback = type;
                if (type === 'up') {
                    feedbackUpBtn.classList.add('active');
                    feedbackDownBtn.classList.remove('active');
                } else {
                    feedbackDownBtn.classList.add('active');
                    feedbackUpBtn.classList.remove('active');
                }
                refreshStatsAndRuns();
            }
        } catch (error) {
            console.error("Feedback error:", error);
        }
    }

    // Clear Database Handler
    clearDbBtn.addEventListener('click', async () => {
        if (!confirm('Are you sure you want to delete all indexed document chunks? This will wipe the vector database.')) {
            return;
        }

        try {
            const response = await fetch('/api/clear', { method: 'POST' });
            if (response.ok) {
                alert('Database cleared successfully.');
                // Reset UI to initial state
                responsePlaceholder.style.display = 'flex';
                responseContent.style.display = 'none';
                feedbackContainer.style.display = 'none';
                refreshStatsAndRuns();
            } else {
                alert('Failed to clear database.');
            }
        } catch (error) {
            alert('Connection error.');
        }
    });

    // Helper functions
    function showIngestStatus(msg, type) {
        ingestStatus.className = 'status-msg';
        if (msg) {
            ingestStatus.classList.add(type);
            ingestStatus.textContent = msg;
        } else {
            ingestStatus.textContent = '';
        }
    }

    function setBtnLoading(button, isLoading) {
        const textSpan = button.querySelector('.btn-text');
        const loader = button.querySelector('.btn-loader');
        
        if (isLoading) {
            button.disabled = true;
            textSpan.style.opacity = '0.5';
            loader.style.display = 'block';
        } else {
            button.disabled = false;
            textSpan.style.opacity = '1';
            loader.style.display = 'none';
        }
    }

    function escapeHtml(text) {
        const map = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#039;'
        };
        return text.replace(/[&<>"']/g, function(m) { return map[m]; });
    }

    // Fetch Stats & Ingest Runs
    async function refreshStatsAndRuns() {
        try {
            // Fetch Metrics & Stats
            const metricsResponse = await fetch('/api/metrics');
            if (metricsResponse.ok) {
                const stats = await metricsResponse.json();
                statChunks.textContent = stats.total_chunks || 0;
                statDocs.textContent = stats.unique_documents ? stats.unique_documents.length : 0;
                statLatency.textContent = stats.avg_query_latency_seconds ? `${(stats.avg_query_latency_seconds * 1000).toFixed(0)}ms` : '0ms';
                
                const totalFb = (stats.thumbs_up_count || 0) + (stats.thumbs_down_count || 0);
                const score = totalFb > 0 ? Math.round((stats.thumbs_up_count / totalFb) * 100) : 0;
                statFeedback.textContent = totalFb > 0 ? `${score}%` : 'N/A';
            }

            // Fetch Experiment Runs
            const runsResponse = await fetch('/api/experiments');
            if (runsResponse.ok) {
                const data = await runsResponse.json();
                runsTableBody.innerHTML = '';
                
                if (data.experiments && data.experiments.length > 0) {
                    data.experiments.forEach(run => {
                        const tr = document.createElement('tr');
                        
                        let paramHtml = '';
                        let metricHtml = '';
                        
                        // Parse parameters based on type
                        if (run.type === 'ingestion') {
                            paramHtml = `
                                <span class="param-item">file: <strong>${run.parameters.filename}</strong></span>
                                <span class="param-item">size: <strong>${run.parameters.chunk_size}ch</strong></span>
                                <span class="param-item">overlap: <strong>${run.parameters.chunk_overlap}ch</strong></span>
                            `;
                            metricHtml = `
                                <span class="metric-item">chunks: <strong>${run.metrics.chunks_count}</strong></span>
                                <span class="metric-item">latency: <strong>${(run.metrics.latency_seconds * 1000).toFixed(0)}ms</strong></span>
                            `;
                        } else if (run.type === 'query_evaluation') {
                            paramHtml = `
                                <span class="param-item" title="${run.parameters.query}">query: <strong>"${run.parameters.query}"</strong></span>
                                <span class="param-item">top_k: <strong>${run.parameters.top_k}</strong></span>
                            `;
                            metricHtml = `
                                <span class="metric-item">latency: <strong>${(run.metrics.latency_seconds * 1000).toFixed(0)}ms</strong></span>
                                <span class="metric-item">avg_score: <strong>${Math.round(run.metrics.score_mean * 100)}%</strong></span>
                            `;
                        }

                        tr.innerHTML = `
                            <td><span class="run-id-badge">${run.run_id}</span></td>
                            <td>${run.timestamp}</td>
                            <td><span class="run-type-badge ${run.type === 'ingestion' ? 'ingestion' : 'query'}">${run.type}</span></td>
                            <td class="params-cell">${paramHtml}</td>
                            <td class="metrics-cell">${metricHtml}</td>
                        `;
                        runsTableBody.appendChild(tr);
                    });
                } else {
                    runsTableBody.innerHTML = `
                        <tr>
                            <td colspan="5" class="table-placeholder">No experiment runs recorded yet. Ingest files or execute queries to register runs.</td>
                        </tr>
                    `;
                }
            }
        } catch (error) {
            console.error('Error refreshing statistics:', error);
        }
    }

    // Initial load
    refreshStatsAndRuns();
});
