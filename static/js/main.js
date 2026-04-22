function showTab(tabId) {
    // Hide all tab contents
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Deactivate all tab buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Show selected tab and activate button
    document.getElementById(tabId).classList.add('active');
    event.currentTarget.classList.add('active');
}

document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData.entries());
    
    // Convert numerical values
    for (let key in data) {
        if (!isNaN(data[key]) && data[key] !== '') {
            data[key] = parseFloat(data[key]);
        }
    }
    
    const resultDiv = document.getElementById('result');
    const badge = document.getElementById('badge');
    const probP = document.getElementById('probability');
    const btn = e.target.querySelector('.predict-btn');
    
    // Loading state
    btn.disabled = true;
    btn.innerHTML = '<span>Processing Data...</span>';
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (result.success) {
            resultDiv.style.display = 'block';
            badge.textContent = result.status;
            badge.className = 'result-badge ' + (result.prediction === 1 ? 'promoted' : 'not-promoted');
            probP.textContent = `Promotion Probability: ${(result.probability * 100).toFixed(2)}%`;
            
            // Scroll to result
            resultDiv.scrollIntoView({ behavior: 'smooth' });
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        alert('Failed to connect to server: ' + error.message);
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<span>Analyze Promotion Potential</span>';
    }
});
