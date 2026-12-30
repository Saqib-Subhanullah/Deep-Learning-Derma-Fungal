const get = id => document.getElementById(id);
let selected;
let lastReport;
let previewUrl;
let sampleIndex = 100;

function choose(blob) {
    selected = blob;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(blob);
    get('preview').src = previewUrl;
    get('preview').hidden = false;
    get('placeholder').hidden = true;
    get('analyze').disabled = false;
    get('results').hidden = true;
    get('status').textContent = 'Image ready.';
}

get('sample').addEventListener('click', async () => {
    try {
        const response = await fetch('/api/sample/' + sampleIndex);
        if (!response.ok) throw new Error('Sample could not be loaded.');
        const sample = await response.json();
        const bytes = Uint8Array.from(atob(sample.image.split(',')[1]), value => value.charCodeAt(0));
        choose(new Blob([bytes], { type: 'image/png' }));
        sampleIndex = (sampleIndex + 1) % 1797;
    } catch (error) {
        get('status').textContent = error.message;
    }
});

get('file').addEventListener('change', event => {
    const file = event.target.files[0];
    if (!file) return;
    if (!['image/png', 'image/jpeg'].includes(file.type) || file.size > 2 * 1024 * 1024) {
        get('status').textContent = 'Choose a PNG or JPEG up to 2 MB.';
        return;
    }
    choose(file);
});

get('analyze').addEventListener('click', async () => {
    const input = selected;
    get('analyze').disabled = true;
    get('results').hidden = true;
    get('status').textContent = 'Analyzing image…';
    try {
        const response = await fetch('/api/analyze', {
            method: 'POST', headers: {'Content-Type': input.type}, body: input,
        });
        const data = await response.json();
        if (input !== selected) return;
        if (!response.ok) throw new Error(data.detail || 'Analysis failed.');
        if (data.status === 'rejected') {
            get('status').textContent = data.message;
            return;
        }
        const { heatmap, overlay, ...report } = data;
        lastReport = report;
        get('status').textContent = data.status === 'uncertain' ? 'The score is below the demo threshold.' : 'Analysis complete.';
        get('prediction').textContent = data.status === 'uncertain' ? 'Uncertain result' : 'Predicted digit ' + data.alternatives[0].label;
        get('scores').replaceChildren(...data.alternatives.map(({label, score}) => {
            const row = document.createElement('li');
            row.textContent = label + ' — ' + (100 * score).toFixed(1) + '%';
            return row;
        }));
        get('heat').src = heatmap;
        get('overlay').src = overlay;
        get('results').hidden = false;
    } catch (error) {
        get('status').textContent = error.message;
    } finally {
        get('analyze').disabled = !selected;
    }
});

get('save').addEventListener('click', () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(lastReport, null, 2)], {type: 'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'digit-result.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
});

