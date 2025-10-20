let pieChart, lineChart;

async function fetchDashboardData() {
    try {
        const response = await fetch('/api/dashboard_data');
        const data = await response.json();
        
        if (data.error) {
            console.error('Error fetching dashboard data:', data.error);
            return;
        }
        
        updateStatistics(data.statistics);
        updateCharts(data.statistics, data.history);
        updateHistoryTable(data.history);
    } catch (error) {
        console.error('Error fetching dashboard data:', error);
    }
}

function updateStatistics(stats) {
    document.getElementById('totalPredictions').textContent = stats.total;
    document.getElementById('hateSpeech').textContent = stats.hate_speech;
    document.getElementById('hatePercentage').textContent = stats.hate_percentage + '%';
    document.getElementById('notHateSpeech').textContent = stats.not_hate_speech;
    document.getElementById('notHatePercentage').textContent = stats.not_hate_percentage + '%';
    document.getElementById('profanityCount').textContent = stats.profanity_count || 0;
    document.getElementById('profanityPercentage').textContent = (stats.profanity_percentage || 0) + '%';
}

function updateCharts(stats, history) {
    // Destroy existing charts
    if (pieChart) pieChart.destroy();
    if (lineChart) lineChart.destroy();
    
    // Pie Chart
    const pieCtx = document.getElementById('pieChart').getContext('2d');
    pieChart = new Chart(pieCtx, {
        type: 'pie',
        data: {
            labels: ['Hate Speech', 'Not Hate Speech'],
            datasets: [{
                data: [stats.hate_speech, stats.not_hate_speech],
                backgroundColor: ['#ff6b6b', '#51cf66'],
                borderWidth: 2,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        padding: 15,
                        font: { size: 12 }
                    }
                }
            }
        }
    });
    
    // Line Chart - Recent predictions
    const lineCtx = document.getElementById('barChart').getContext('2d');
    const recentData = history.slice(0, 10).reverse();
    const labels = recentData.map((_, i) => `#${i + 1}`);
    const hateSpeechData = recentData.map(pred => pred.result === 'Hate Speech' ? 1 : 0);
    const notHateSpeechData = recentData.map(pred => pred.result === 'Not Hate Speech' ? 1 : 0);
    
    lineChart = new Chart(lineCtx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Hate Speech',
                    data: hateSpeechData,
                    backgroundColor: 'rgba(255, 107, 107, 0.2)',
                    borderColor: '#ff6b6b',
                    borderWidth: 3,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 5,
                    pointBackgroundColor: '#ff6b6b',
                    pointBorderColor: '#fff',
                    pointBorderWidth: 2,
                    pointHoverRadius: 7
                },
                {
                    label: 'Not Hate Speech',
                    data: notHateSpeechData,
                    backgroundColor: 'rgba(81, 207, 102, 0.2)',
                    borderColor: '#51cf66',
                    borderWidth: 3,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 5,
                    pointBackgroundColor: '#51cf66',
                    pointBorderColor: '#fff',
                    pointBorderWidth: 2,
                    pointHoverRadius: 7
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        stepSize: 1,
                        callback: function(value) {
                            return value === 1 ? 'Yes' : 'No';
                        }
                    },
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                },
                x: {
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                }
            },
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        padding: 15,
                        font: { size: 12 },
                        usePointStyle: true
                    }
                }
            },
            interaction: {
                intersect: false,
                mode: 'index'
            }
        }
    });
}

function updateHistoryTable(history) {
    const tbody = document.getElementById('historyBody');
    
    if (history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" class="no-data">No predictions yet</td></tr>';
        return;
    }
    
    tbody.innerHTML = history.map((pred, index) => {
        const rowClass = pred.result === 'Hate Speech' ? 'hate-row' : 'safe-row';
        const profanityBadge = pred.contains_profanity 
            ? '<span class="profanity-badge profanity-yes">Yes</span>' 
            : '<span class="profanity-badge profanity-no">No</span>';
        
        const profanityInfo = pred.contains_profanity && pred.profanity_words && pred.profanity_words.length > 0
            ? `<div class="profanity-words">Words: ${pred.profanity_words.join(', ')}</div>`
            : '';
        
        const displayText = pred.contains_profanity && pred.censored_text 
            ? pred.censored_text 
            : pred.text;
        
        return `
            <tr class="${rowClass}">
                <td>${index + 1}</td>
                <td>
                    <div>${displayText}</div>
                    ${profanityInfo}
                </td>
                <td><strong>${pred.result}</strong></td>
                <td>${profanityBadge}</td>
                <td>${pred.type || 'text'}</td>
                <td>${pred.timestamp}</td>
            </tr>
        `;
    }).join('');
}

// Initial load
fetchDashboardData();

// Refresh every 30 seconds
setInterval(fetchDashboardData, 30000);