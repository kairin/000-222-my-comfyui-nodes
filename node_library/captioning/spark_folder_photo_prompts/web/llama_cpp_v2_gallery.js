const historyCache = new Map();

const CSS = `
.comfy-v2-gallery{font:21px/1.4 system-ui,sans-serif;color:#edf3fa;min-width:0}
.comfy-v2-gallery *{box-sizing:border-box}
.comfy-v2-gallery .cvg-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:0 0 10px}
.comfy-v2-gallery .cvg-title{font-size:22px;font-weight:650;margin:0}
.comfy-v2-gallery .cvg-status{color:#a6b4c2;font-size:19px;flex:1 1 180px}
.comfy-v2-gallery button{background:#27384a;color:#edf3fa;border:1px solid #486078;border-radius:6px;padding:5px 10px;cursor:pointer}
.comfy-v2-gallery button:disabled{opacity:.55;cursor:wait}
.comfy-v2-gallery .cvg-strip{display:flex;gap:9px;overflow:auto;padding:2px 1px 8px;align-items:flex-start}
.comfy-v2-gallery .cvg-card{flex:0 0 190px;min-width:0;background:#17212c;border:1px solid #344556;border-radius:8px;padding:8px}
.comfy-v2-gallery .cvg-card h4{font-size:20px;line-height:1.35;margin:0 0 7px;min-height:32px}
.comfy-v2-gallery img{display:block;width:100%;height:150px;object-fit:contain;background:#090d12;border-radius:4px}
.comfy-v2-gallery .cvg-empty{height:150px;display:grid;place-items:center;text-align:center;padding:10px;color:#a6b4c2;background:#090d12;border-radius:4px}
.comfy-v2-gallery .cvg-meta{font-size:16px;color:#a6b4c2;margin-top:6px;overflow-wrap:anywhere}
`;

function ensureStyle(doc) {
  if (doc.getElementById('comfy-v2-gallery-style')) return;
  const style = doc.createElement('style');
  style.id = 'comfy-v2-gallery-style';
  style.textContent = CSS;
  doc.head.append(style);
}

/** Select only history records whose embedded workflow ID exactly matches this graph. */
export function selectMatchingRun(history, graphId, manifest) {
  const manifestEntries = manifest?.entries ?? manifest?.rows?.flatMap(r => r.entries ?? []) ?? [];
  const entries = manifestEntries.filter(e => e && e.node_id != null);
  const byId = new Map(entries.map(e => [String(e.node_id), e]));
  const matches = Object.entries(history ?? {}).filter(([, record]) => {
    const prompt = record?.prompt;
    if (!Array.isArray(prompt)) return false;
    const embeddedId = prompt[3]?.extra_pnginfo?.workflow?.id;
    if (embeddedId !== graphId) return false;
    const executed = prompt[2];
    if (!executed || typeof executed !== 'object') return false;
    return Object.entries(executed).some(([id, node]) => {
      const expected = byId.get(String(id));
      return expected && node?._meta?.title === expected.title && record.outputs?.[String(id)]?.images?.length;
    });
  });
  matches.sort((a, b) => Number(b[1]?.prompt?.[0] ?? 0) - Number(a[1]?.prompt?.[0] ?? 0));
  return matches[0] ?? null;
}

/** Mount a passive history gallery into a row panel. Never queues or mutates a workflow. */
export function mountGallery(host, row, { api, graphId, manifest, rowForNode = () => null, retained = async () => [] } = {}) {
  if (!host || !row || !graphId || !manifest) throw new TypeError('host, row, graphId, and manifest are required');
  const doc = host.ownerDocument ?? document;
  ensureStyle(doc);
  const entries = row.entries ?? [];
  const root = doc.createElement('div');
  root.className = 'comfy-v2-gallery';
  const head = doc.createElement('div'); head.className = 'cvg-head';
  const title = doc.createElement('h3'); title.className = 'cvg-title'; title.textContent = 'Last execution outputs';
  const status = doc.createElement('span'); status.className = 'cvg-status'; status.textContent = 'No matching history loaded';
  const refresh = doc.createElement('button'); refresh.type = 'button'; refresh.textContent = 'Refresh'; refresh.setAttribute('aria-label', 'Refresh saved outputs');
  const strip = doc.createElement('div'); strip.className = 'cvg-strip';
  head.append(title, status, refresh); root.append(head, strip); host.replaceChildren(root);

  const render = (outputs, cardEntries = entries) => {
    strip.replaceChildren();
    for (const entry of cardEntries) {
      const card = doc.createElement('article'); card.className = 'cvg-card';
      const heading = doc.createElement('h4'); heading.textContent = entry.title ?? `Node ${entry.node_id}`; card.append(heading);
      const images = outputs?.[String(entry.node_id)]?.images ?? [];
      if (images.length) {
        for (const imageData of images) {
          const img = doc.createElement('img'); img.loading = 'lazy'; img.alt = heading.textContent;
          const url = imageURL(api, imageData);
          img.src = url.href;
          const link = doc.createElement('a'); link.href = url.href; link.target = '_blank'; link.rel = 'noopener';
          link.append(img); card.append(link);
          if (imageData.metadata_url?.startsWith('/view?')) {
            const metaLink = doc.createElement('a'); metaLink.href = api.apiURL(imageData.metadata_url);
            metaLink.target = '_blank'; metaLink.rel = 'noopener'; metaLink.textContent = 'Image metadata';
            card.append(metaLink);
          }
        }
      } else {
        const empty = doc.createElement('div'); empty.className = 'cvg-empty';
        empty.textContent = entry.persistence === 'saved'
          ? 'No saved image for this node in the last execution.'
          : 'Not persisted in history; this preview is transient.';
        card.append(empty);
      }
      const meta = doc.createElement('div'); meta.className = 'cvg-meta';
      meta.textContent = `Node ${entry.node_id} · ${entry.type ?? 'image output'}`; card.append(meta); strip.append(card);
    }
  };
  const load = async (force = false) => {
    refresh.disabled = true; status.textContent = 'Checking saved history…';
    try {
      const [history, retainedRecords] = await Promise.all([loadHistory(api, graphId, force), retained(force).catch(() => [])]);
      const outputs = {};
      const listed = new Map(entries.map(entry => [String(entry.node_id), entry]));
      const cardEntries = [...entries];
      for (const record of latestRecords(history, graphId)) {
        const prompt = record.prompt[2];
        for (const [id, output] of Object.entries(record.outputs ?? {})) {
          if (!output.images?.length || outputs[id]) continue;
          const expected = listed.get(id);
          const title = prompt[id]?._meta?.title;
          if (expected && title !== expected.title) continue;
          if (!expected && rowForNode(id, record) !== row.number) continue;
          if (!expected) cardEntries.push({node_id:id, title:title || prompt[id]?.class_type || id, type:'Captured preview'});
          outputs[id] = {...output, sourcePromptId:record.prompt[1]};
        }
      }
      for (const entry of retainedRecords) {
        const id = String(entry.node_id);
        if (outputs[id] && !outputs[id].retained) {
          const sameRun = outputs[id].sourcePromptId === entry.source_prompt_id;
          if (!sameRun) continue;
          outputs[id] = {retained:true, images:[]};
        }
        if (!outputs[id]) {
          outputs[id] = {retained:true, images:[]};
          if (!listed.has(id)) cardEntries.push({node_id:id,title:entry.title || entry.node_type || id,type:'Retained preview'});
        }
        outputs[id].images.push(entry);
      }
      const count = Object.keys(outputs).length;
      status.textContent = count ? `${count} outputs across recent V2 runs` : 'No completed V2 run has recorded these outputs';
      render(outputs, cardEntries);
    } catch (error) {
      status.textContent = `History unavailable · ${error?.message ?? 'request failed'}`;
      render({});
    } finally { refresh.disabled = false; }
  };
  const reload = () => load(true);
  refresh.addEventListener('click', reload);
  let refreshTimer;
  const onCompleted = event => {
    if (event.detail?.workflow_id !== graphId && event.detail?.workflow_metadata?.workflow_id !== graphId) return;
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(() => {
      historyCache.delete(graphId);
      void load();
    }, 800);
  };
  api.addEventListener('execution_success', onCompleted);
  void load();
  return { element: root, refresh: reload, destroy() {
    clearTimeout(refreshTimer);
    api.removeEventListener('execution_success', onCompleted);
    refresh.removeEventListener('click', reload);
    root.remove();
  } };
}


export function loadHistory(api, graphId, force = false) {
  const cached = historyCache.get(graphId);
  if (!force && cached && Date.now() - cached.at < 8000) return cached.promise;
  const promise = (async () => {
    const query = new URLSearchParams({workflow_id: graphId, status: 'completed', limit: '16'});
    const response = await api.fetchApi('/jobs?' + query, {cache: 'no-store'});
    if (!response.ok) throw Error(`Jobs request returned ${response.status}`);
    const result = await response.json();
    const history = {};
    for (const job of result.jobs ?? []) {
      const record = await api.fetchApi('/history/' + encodeURIComponent(job.id), {cache: 'no-store'});
      if (record.ok) Object.assign(history, await record.json());
    }
    return history;
  })();
  historyCache.set(graphId, {at: Date.now(), promise});
  return promise;
}


export function latestRecords(history, graphId) {
  return Object.values(history).filter(record => record.prompt?.[3]?.extra_pnginfo?.workflow?.id===graphId)
    .sort((a,b) => b.prompt[0]-a.prompt[0]);
}

export function imageURL(api, image) {
  if (image.url?.startsWith('/view?') || image.url?.startsWith('/llama-v2-trace/assets/')) {
    return new URL(api.apiURL(image.url), location.href);
  }
  const url = new URL(api.apiURL('/view'), location.href);
  url.search = new URLSearchParams({filename:image.filename, subfolder:image.subfolder ?? '', type:image.type ?? 'output'});
  return url;
}
