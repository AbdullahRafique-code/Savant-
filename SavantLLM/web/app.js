const $ = (id) => document.getElementById(id)

// Escape paper text before adding citation buttons to the HTML
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  )
let state,
  active,
  serial = 0,
  bits = [1, 0, 1, 0]
const pretty = (s) => s.replaceAll('_', ' ').replace(/\b\w/g, (w) => w.toUpperCase())

// Keep the current paper in this tab.
let uploadedPaper

// Use the raw completion API because Savant has its own prompt format.
let webModel, webKind, samplePapers, userDoc
const weightHost='https://savant-100m-models.vercel.app/'
async function writeText(kind,prompt) {
  const mode=$('mode')
  try {
    if (!webModel || kind!==webKind) {
      mode.textContent='Downloading Savant '+kind+' · 65 MB'
      if(webModel) await webModel.exit()
      webModel=null
      const {Wllama}=await import('/wllama.js')
      const file=await fetch(weightHost+kind+'.gguf').catch(()=>{throw Error('The model is still downloading or unavailable. You can use paper search with generation off.')})
      if(!file.ok) throw Error('The download failed. You can still search your paper.')
      const reader = file.body.getReader()
      const parts = []
      let received = 0
      for (;;) {
        const {done, value} = await reader.read()
        if (done) break
        parts.push(value)
        received += value.length
        mode.textContent = 'Savant ' + kind + ' · ' + Math.floor(received/1000000) + ' / 65 MB'
      }
      const blob = new Blob(parts)
      if(blob.size!==(kind==='Chat'?65088448:65088544)) throw Error('Incomplete model download. Please retry.')
      mode.textContent='Loading Savant '+kind+'…'
      const model=new Wllama({default:new URL('/wllama.wasm',location.href).href},{suppressNativeLog:true})
      await model.loadModel([blob],{n_ctx:2048,n_threads:1,n_batch:128,n_gpu_layers:0,n_parallel:1,jinja:false,chat_template:"chatml",warmup:false})
      webKind=kind
      webModel=model
    }
    mode.textContent='Generating on your device…'
    const out=await webModel.createCompletion({prompt,max_tokens:72,temperature:0,stop:['[endturn]','[user]','[endoftext]'],repeat_penalty:kind==='Chat'?1.18:1})
    return out.choices[0].text.split(/\[(?:endturn|user|endoftext|assistant)\]/)[0].trim()
  } finally { mode.textContent='Savant 100M · Browser inference' }
}
const tidy=s=>s.replace(/\[(?:bos|user|assistant|context|system|endturn|S\d+)\]/g,'').replace(/\s+/g,' ').trim()
function makeIndex(p) {
  p.index=[]
  for(const [section,para] of p.sections) {
    const words=para.trim().split(/\s+/)
    for(let n=0;n<words.length;n+=128) {
      const text=words.slice(n,n+150).join(' ')
      if(text) p.index.push({id:p.index.length+1,section,text})
      if(n+150>=words.length)break
    }
  }
  p.chunks=p.index.length
  return p
}
const terms=s=>[...new Set((s.toLowerCase().match(/[\p{L}\d]+/gu)||[]).filter(w=>w.length>1&&!/^(a|and|the|for|with|which|that|this|can|what|when|was|were|are|is|used|paper|does|did|in|how|of|to|it|their|on|an|from|by|they|do|as|at)$/.test(w)))]
function retrieve(p,q) {
  const summary=/summari[sz]e|summary|overview/i.test(q)
  const words=terms(q)
  const bags=p.index.map(h=>terms(h.section+' '+h.text))
  const idf=words.map(w=>Math.log(1+p.index.length/(1+bags.filter(b=>b.includes(w)).length)))
  const score=b=>words.reduce((s,w,i)=>s+(b.includes(w)?idf[i]:0),0)
  const hits=summary?p.index.slice(0,1):p.index.map((h,i)=>({...h,score:score(bags[i])})).filter(h=>h.score>0).sort((a,b)=>b.score-a.score).slice(0,3)
  const sentences=hits.flatMap((h,i)=>h.text.split(/(?<=[.!?])\s+/).filter(s=>s.length>24&&s.length<650).map(s=>({text:s+' [S'+(i+1)+']',value:summary?1:score(terms(s))}))).filter(s=>s.value>0).sort((a,b)=>b.value-a.value)
  return {hits,answer:sentences.slice(0,2).map(s=>s.text).join(' ')||'The supplied passages do not answer this question.'}
}
async function api(path,d={}) {
  if(path==='info'){
    const [info,papers]=await Promise.all(['info','papers'].map(n=>fetch('/'+n+'.json').then(r=>r.json())))
    samplePapers=papers
    Object.values(samplePapers).forEach(makeIndex)
    return info
  }
  if(path==='model')return {demo:true,loaded:true,device:'cpu',model:'savant_sft'}
  if(path==='document') {
    userDoc=makeIndex({id:'pdf',title:d.title,sections:d.pages.map((s,i)=>['Page '+(i+1),s]),intro:d.pages.join(' ').slice(0,900),tokens:d.pages.join(' ').split(/\s+/).length,metadata:{authors:{text:d.author,section:'PDF metadata'},title:{text:d.title,section:'PDF title'}},classes:{},questions:[]})
    return userDoc
  }
  if(path==='chat')return {text:await writeText('Chat','[bos]'+d.history.slice(-2).map(([q,a])=>'[user]'+tidy(q).slice(0,280)+'[endturn]\n[assistant]'+tidy(a).slice(0,280)+'[endturn]\n').join('')+'[user]'+tidy(d.question).slice(0,650)+'[endturn]\n[assistant]')}
  const p=d.id==='pdf'?userDoc:samplePapers[d.id]
  if(path==='paper')return p
  const q=tidy(d.question)
  const attr=/who (is|are|wrote)|author[s]?\??$/i.test(q)?'authors':/when.*publish|publication date/i.test(q)?'published':/title/i.test(q)?'title':null
  if(attr){const field=p.metadata[attr];return {metadata:true,hits:field?.text?[field]:[],answer:field?.text?field.text+' [S1]':'Unavailable in the document details.'}}
  const result=retrieve(p,q)
  if(d.draft&&result.hits.length){
    const ctx=result.hits.map((h,i)=>'[S'+(i+1)+'] '+tidy(h.text).slice(0,750)).join('\n')
    const text=await writeText('Instruct','[bos][system]Use only the passages. Cite each answer with its source number. If evidence is missing, say so.[endturn]\n[context]'+ctx+'[endturn]\n[user]'+q.slice(0,480)+'[endturn]\n[assistant]')
    const refs=[...text.matchAll(/\[S(\d+)\]/g)]
    result.draft={text,references_in_range:refs.length>0&&refs.every(m=>Number(m[1])>0&&Number(m[1])<=result.hits.length)}
  }
  return result
}
// Show the error on the desk so it is visible without opening the console
function problem(e) {
  $('error').hidden = false
  $('error').textContent = e.message
}
let changingModel = false,
  wasLoaded = false,
  answering = false
let chatHistory = []

// Change the workspace without sending paper content into the chat
function selectMode(chat) {
  if (changingModel || answering) return
  $('paperPanel').hidden = chat
  $('chatPanel').hidden = !chat
  $('paperMode').setAttribute('aria-pressed', String(!chat))
  $('chatMode').setAttribute('aria-pressed', String(chat))
  $('error').hidden = true
  if (!state?.demo && state?.chat_available && state.loaded && (state.model === 'savant_chat') !== chat) {
    changeModel('load')
  } else if (state) renderModel(state)
  if (chat) $('message').focus({ preventScroll: true })
}
$('paperMode').onclick = () => {
  if (!state || changingModel || answering) return
  if (active) selectMode(false)
  else openPaper(state.papers[0].id)
}
$('chatMode').onclick = () => selectMode(true)

// One active worker is shared, the messages stay in this tab only
function chatControls() {
  const ready = state?.loaded && !changingModel
  $('sendChat').disabled = !ready || answering
  $('clearChat').disabled = answering || !$('messages').childElementCount
  $('chatHint').textContent = changingModel
    ? 'Updating model…'
    : !ready
      ? 'Click Load model above to start chatting.'
      : answering
        ? 'Savant is working…'
        : 'Enter to send · Shift + Enter for a new line'
}

// Render both the question and the generated text as plain text
function addMessage(name, text) {
  const row = document.createElement('div')
  row.className = name === 'You' ? 'turn mine' : 'turn'
  const label = document.createElement('b')
  label.textContent = name
  row.append(label, text)
  $('messages').append(row)
  $('messages').scrollTop = $('messages').scrollHeight
  return row
}

// Clearing the thread also clears the context for the next question
$('clearChat').onclick = () => {
  chatHistory = []
  $('messages').replaceChildren()
  $('message').value = ''
  $('error').hidden = true
  chatControls()
}
$('message').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    if (!$('sendChat').disabled) $('directForm').requestSubmit()
  }
}

// Direct chat has its own endpoint. No paper id, passages or evidence request
$('directForm').onsubmit = async (e) => {
  e.preventDefault()
  const question = $('message').value.trim()
  if (!question || $('sendChat').disabled) return
  $('error').hidden = true
  answering = true
  $('modelToggle').disabled = true
  $('message').value = ''
  const row = addMessage('You', question)
  chatControls()
  try {
    const reply = await api('chat', { question, history: chatHistory })
    if (reply.text) {
      addMessage('Savant', reply.text)
      chatHistory = [...chatHistory, [question, reply.text]].slice(-2)
    } else {
      addMessage('Savant', 'The model stopped before generating an answer. Try rephrasing.')
    }
  } catch (error) {
    row.remove()
    if (!$('message').value) $('message').value = question
    problem(error)
    await refreshModel()
  } finally {
    answering = false
    $('modelToggle').disabled = changingModel || !state.model
    chatControls()
  }
}

// Loading enables drafts. Keep the reader's own choice on later refreshes
function renderModel(status) {
  const { loaded, device } = status
  Object.assign(state, status)
  const chat = !$('chatPanel').hidden
  const model = state.demo ? (chat ? 'savant_chat' : 'savant_sft') : loaded ? status.model
    : chat && state.chat_available ? 'savant_chat' : state.paper_model || status.model
  $('chatCheckpoint').textContent = state.chat_available
    ? 'The first message downloads a 65 MB Chat model. Verify factual answers.'
    : 'Using the paper checkpoint. It may repeat itself or give incorrect answers.'
  chatControls()
  const name = {
    savant_sft: 'Savant 100M · Paper',
    savant_chat: 'Savant 100M · Chat',
    rescue_sft: 'Savant 100M · early',
    local_sft: 'Savant 100M · pilot',
  }[model]
  const action = loaded ? 'Unload model' : 'Load model'
  const progress = loaded && state.chat_available && (model === 'savant_chat') !== chat
    ? 'Switching…' : loaded ? 'Unloading…' : 'Loading…'
  $('modelControl').classList.toggle('ready', loaded)
  $('modelControl').setAttribute('aria-busy', String(changingModel))
  $('mode').textContent = !model
    ? 'No instruction checkpoint'
    : name +
      ' · ' +
      (changingModel
        ? progress
        : loaded
          ? state.demo ? 'Q4 · runs in browser' : 'Loaded on ' + (device === 'cuda' ? 'GPU' : 'CPU')
          : 'Unloaded')
  $('modelToggle').textContent = changingModel ? progress : action
  $('modelToggle').disabled = changingModel || answering || !model
  $('cpuMode').disabled = loaded || changingModel
  if (loaded) $('cpuMode').checked = device === 'cpu'
  if (loaded && !wasLoaded) $('draft').checked = false
  wasLoaded = loaded
  $('modelToggle').hidden = !model || state.demo
  for (const id of ['rank', 'draft']) {
    $(id).disabled = !loaded || changingModel
    if (!loaded) $(id).checked = false
  }
  $('modelHint').hidden = false
  $('modelHint').textContent = changingModel
    ? loaded
      ? 'Releasing model memory…'
      : 'Opening the checkpoint. The first load can take a few seconds…'
    : loaded
      ? 'Ask a question to see paper evidence and the optional draft. Each model downloads 65 MB on first use.'
      : model
        ? 'Paper search is ready. Load Savant for drafts. Select Use CPU first to keep the GPU free.'
        : 'Paper search is available without a model checkpoint.'
}

// Another tab may have unloaded the same model
async function refreshModel() {
  if (!state || changingModel) return
  try {
    const status = await api('model')
    if (!changingModel) renderModel(status)
  } catch (e) {
    problem(e)
  }
}
window.addEventListener('focus', refreshModel)

// Keep one model in memory. Changing modes releases the old worker first
$('modelToggle').onclick = () => changeModel(state.loaded ? 'unload' : 'load')
async function changeModel(action) {
  if (!state || changingModel || answering) return
  changingModel = true
  $('error').hidden = true
  renderModel(state)
  let status = state
  try {
    status = await api('model/' + action, {
      cpu: $('cpuMode').checked,
      chat: !$('chatPanel').hidden,
    })
  } catch (e) {
    problem(e)
    status = await api('model').catch(() => state)
  } finally {
    changingModel = false
    renderModel(status)
  }
}

// Switching between the paper, training results and logic gates
function tab(id) {
  for (const b of document.querySelectorAll('nav button')) {
    const selected = b.dataset.tab === id
    b.classList.toggle('selected', selected)
    $(b.dataset.tab).hidden = !selected
    if (selected) $('current').textContent = b.textContent
  }
  $('error').hidden = true
  window.scrollTo(0, 0)
}
document.querySelectorAll('nav button').forEach((b) => (b.onclick = () => tab(b.dataset.tab)))

// One button per paper, highlighting the selected one
function library() {
  $('papers').replaceChildren()
  state.papers.forEach((p, i) => {
    const b = document.createElement('button')
    b.className = 'doc' + (p.id === active?.id ? ' selected' : '')
    b.innerHTML = '<b>' + String(i + 1).padStart(2, '0') + '</b><span>' + esc(p.title) + '</span>'
    b.title = p.title
    b.onclick = () => openPaper(p.id)
    $('papers').append(b)
  })
}

// Ignore old replies if another paper was selected in the meantime
async function openPaper(id, file) {
  const seq = ++serial
  tab('desk')
  selectMode(false)
  $('ask').disabled = true
  $('ask').textContent = 'Reading…'
  try {
    let p
    if (state.demo && file) {
      const { readPDF } = await import('/read-pdf.js')
      p = await api('document', await readPDF(file))
    } else if (state.demo && id === 'pdf') p = uploadedPaper
    else p = file ? await api('pdf', file) : await api('paper', { id })
    if (seq !== serial) return
    if (state.demo && file) {
      uploadedPaper = p
    }
    active = p
    if (file)
      state.papers = [{ id: 'pdf', title: p.title }, ...state.papers.filter((p) => p.id !== 'pdf')]
    library()
    $('title').textContent = p.title
    $('meta').innerHTML =
      id === 'pdf'
        ? 'Your PDF'
        : 'QASPER · <a href="https://arxiv.org/abs/' +
          encodeURIComponent(p.id) +
          '" target="_blank" rel="noreferrer">arXiv ' +
          esc(p.id) +
          ' ↗</a>'
    $('details').innerHTML =
      '<span class="pill">' +
      esc(pretty(p.classes['Linear SVM'] || 'Research paper')) +
      '</span><i></i>' +
      p.tokens.toLocaleString() +
      (id === 'pdf' ? ' words<i></i>' : ' tokens<i></i>') +
      p.chunks +
      ' passages'
    $('classifiers').closest('.card').hidden = id === 'pdf'
    $('classifiers').innerHTML = Object.entries(p.classes)
      .map(([m, l]) => '<div class="pair">' + esc(m) + '<b>' + esc(pretty(l)) + '</b></div>')
      .join('')
    $('question').value = ''
    $('responseTitle').textContent = 'Paper overview'
    $('kind').textContent = 'Source text'
    $('answer').textContent = p.intro
    $('generated').replaceChildren()
    $('count').textContent = p.semantic ? 'Keyword search + MiniLM' : 'Keyword search'
    $('hits').innerHTML =
      '<div class="muted">Sources will appear here after you ask a question.</div>'
    $('examples').replaceChildren()
    const prompts =
      id === 'pdf'
        ? ['Summarize this paper', 'What methods were used?', 'What results were reported?']
        : ['Summarize this paper', ...p.questions.slice(0, 2)]
    prompts.push('Who is the author?', 'When was this paper published?')
    for (let q of prompts) {
      const b = document.createElement('button')
      b.className = 'example'
      b.textContent = (q.charAt(0).toUpperCase() + q.slice(1)).replace(/\bner\b/gi, 'NER')
      b.onclick = () => {
        $('question').value = b.textContent
        $('query').requestSubmit()
      }
      $('examples').append(b)
    }
  } catch (e) {
    problem(e)
  } finally {
    if (seq === serial) {
      $('ask').disabled = false
      $('ask').textContent = 'Ask Savant ↗'
    }
  }
}

// Opening a local PDF or submitting a question with Enter
$('upload').onclick = () => $('file').click()
$('file').onchange = (e) => {
  let f = e.target.files[0]
  if (f) openPaper('pdf', f)
  e.target.value = ''
}
$('question').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    if (!$('ask').disabled) $('query').requestSubmit()
  }
}
// Show the evidence first. If generation fails the user can still read the paper
function showEvidence(data) {
  $('responseTitle').textContent = data.ranked ? 'Selected quote' : 'Evidence answer'
  $('kind').textContent = data.ranked ? 'Savant ranked ' + data.ranked + ' quotes' : 'Extractive'
  if (data.metadata) {
    $('responseTitle').textContent = 'Paper details'
    $('kind').textContent = 'Document record'
  }
  $('answer').innerHTML = esc(data.answer).replace(
    /\[S(\d+)\]/g,
    '<button class="source" data-jump="$1">S$1</button>',
  )
  const unit = data.metadata ? 'source' : 'passage'
  $('count').textContent = data.hits.length + ' ' + unit + (data.hits.length === 1 ? '' : 's')
  $('hits').innerHTML =
    data.hits
      .map(
        (h, i) =>
          '<blockquote id="src' +
          (i + 1) +
          '"><span class="source">S' +
          (i + 1) +
          '</span> <b>' +
          esc(h.section) +
          '</b>' +
          (h.id ? ' <small> · Passage ' + h.id + '</small>' : '') +
          (h.url?.startsWith('https://')
            ? ' · <a target="_blank" rel="noreferrer" href="' + esc(h.url) + '">View record ↗</a>'
            : '') +
          '<p>' +
          esc(h.text) +
          '</p></blockquote>',
      )
      .join('') ||
    (data.metadata
      ? '<div class="muted">This field was missing. Check the title page of the original paper.</div>'
      : '<div class="muted">No relevant passages were found in this paper.</div>')
  $('answer')
    .querySelectorAll('button')
    .forEach(
      (b) =>
        (b.onclick = () => {
          let dest = $('src' + b.dataset.jump)
          if (dest) {
            dest.scrollIntoView({ block: 'center', behavior: 'smooth' })
            dest.animate([{ background: '#ceebd8' }, { background: 'white' }], 1800)
          }
        }),
    )
}

// Use the model only when there are passages to answer from
$('query').onsubmit = async (e) => {
  e.preventDefault()
  if (!active || $('ask').disabled) return
  if (answering) {
    problem(Error('Savant is finishing a reply. Please wait before asking again.'))
    return
  }
  if (changingModel) {
    problem(Error('Wait for Savant to finish loading or unloading.'))
    return
  }
  const seq = ++serial
  const request = { id: active.id, question: $('question').value }
  const draft = state.loaded && $('draft').checked
  const rank = state.loaded && $('rank').checked
  $('error').hidden = true
  $('generated').replaceChildren()
  $('ask').disabled = true
  $('ask').textContent = 'Retrieving…'
  answering = true
  chatControls()
  $('modelToggle').disabled = true
  let timer
  try {
    const evidence = await api('ask', request)
    if (seq !== serial) return
    showEvidence(evidence)
    if (evidence.metadata) return
    if (!draft && !rank) return
    if (!evidence.hits.length) {
      $('generated').textContent =
        'No passages matched. Try a term from this paper so Savant has evidence to read.'
      return
    }
    const start = Date.now()
    const progress = () => {
      if (seq !== serial) return
      const action = draft ? 'Writing draft' : 'Choosing a quote'
      $('ask').textContent = action + '…'
      $('generated').textContent =
        action +
        ' on ' +
        state.device.toUpperCase() +
        ' · ' +
        Math.floor((Date.now() - start) / 1000) +
        ' s'
    }
    progress()
    timer = setInterval(progress, 1000)
    const data = await api('ask', { ...request, draft, rank })
    if (seq !== serial) return
    if (data.ranked) showEvidence(data)
    if (data.draft) {
      const note = data.draft.references_in_range
        ? 'Check the claims against the passages.'
        : 'No reliable source ID. Check the evidence above.'
      $('generated').innerHTML =
        '<div class="label">Savant · model draft</div><p>' +
        esc(data.draft.text || 'Savant returned an empty draft. Try a more specific question.') +
        '</p><p class="muted">' +
        note +
        '</p>'
    } else {
      $('generated').textContent = data.ranked ? '' : 'No additional quotes to rank.'
    }
  } catch (e) {
    clearInterval(timer)
    if (seq === serial) {
      problem(e)
      $('generated').textContent = ''
    }
    await refreshModel()
  } finally {
    clearInterval(timer)
    answering = false
    chatControls()
    $('modelToggle').disabled = changingModel || !state.model
    if (seq === serial) {
      $('ask').disabled = false
      $('ask').textContent = 'Ask Savant ↗'
    }
  }
}

// Plotting the saved loss values for each training step
function chart(rows) {
  if (rows.length > 300)
    rows = rows.filter(
      (r, i) => i % Math.ceil(rows.length / 260) === 0 || r.validation || i === rows.length - 1,
    )
  let data = rows.map((r) => r.loss),
    max = Math.max(...data),
    min = Math.min(...data),
    points = rows.map((r, i) => [
      8 + (460 * r.step) / rows.at(-1).step,
      12 + (103 * (max - r.loss)) / (max - min || 1),
    ])
  return (
    '<svg class="graph" viewBox="0 0 480 140" aria-label="Training loss plot"><path d="M8 12H468M8 64H468M8 116H468" stroke="#d8e5dd" fill="none"/><polyline points="' +
    points.map((p) => p.join(',')).join(' ') +
    '" fill="none" stroke="#14775b" stroke-width="3"/>' +
    points
      .map(([x, y]) => '<circle cx="' + x + '" cy="' + y + '" r="3" fill="#14775b"/>')
      .join('') +
    '</svg>'
  )
}

// Reading training and evaluation scores from the local reports
function lab() {
  const labels = {
    local_base: 'Local pretraining pilot',
    local_sft: 'Local instruction pilot',
    rescue_sft: 'Instruction tuning · 147M base',
    colab_l4: 'Colab L4 · interrupted run',
    savant_base: 'Savant pretraining',
    savant_sft: 'Savant instruction tuning',
    savant_chat: 'Savant general chat',
  }
  $('models').innerHTML =
    '<div class="hero"><div class="label">Training records</div><h1>Model lab</h1><p>Local pilot runs validate the pipeline. Cloud curves appear after importing their metrics.</p></div><div class="stats">' +
    [
      ['Parameters', '99,962,880'],
      ['BPE vocabulary', '26,624'],
      ['Context', '2,048 tokens'],
    ]
      .map(
        ([a, b]) =>
          '<div class="card stat"><small>' + a + '</small><strong>' + b + '</strong></div>',
      )
      .join('') +
    '</div><div class="grid wide">' +
    Object.entries(state.runs)
      .map(
        ([key, r]) =>
          '<div class="card"><h2>' +
          labels[key] +
          '</h2><p class="muted">Training loss · ' +
          r.at(-1).step +
          ' updates · ' +
          r.at(-1).targets.toLocaleString() +
          ' predicted tokens</p>' +
          chart(r) +
          '<div class="flex"><span>First logged loss <b>' +
          r[0].loss.toFixed(3) +
          '</b></span><span>Last <b>' +
          r.at(-1).loss.toFixed(3) +
          '</b></span></div><p class="muted">Last validation loss &nbsp; ' +
          (r
            .filter((a) => a.validation_loss)
            .at(-1)
            ?.validation_loss.toFixed(3) || 'Pending') +
          '</p></div>',
      )
      .join('') +
    '</div><div class="card"><h2>Naive Bayes comparison</h2><p class="muted">8,400 training and 3,600 held-out title and abstract pairs, balanced across four domains.</p><table><tr><th>Classifier</th><th>Accuracy</th><th>Macro F1</th></tr>' +
    Object.entries(state.bayes)
      .filter(([k, v]) => v.accuracy)
      .map(
        ([k, v]) =>
          '<tr><td>' +
          esc(k) +
          '</td><td>' +
          (v.accuracy * 100).toFixed(2) +
          '%</td><td>' +
          v.macro_f1.toFixed(3) +
          '</td></tr>',
      )
      .join('') +
    '</table></div>'
  if (state.cloud) {
    $('models').querySelector('.hero p').textContent =
      'The L4 run stopped after its last log at ' +
      state.cloud.replace('T', ' ') +
      '. The saved model used for recovery reached step 4,500. The two runs overlap, so their totals cannot be added.' +
      (state.cloud_error ? ' Last recorded error — ' + state.cloud_error : '')
  }
  const chat = state.experiments?.chat
  if (chat) {
    const panel = document.createElement('div')
    panel.className = 'card'
    panel.style.marginBottom = '20px'
    panel.innerHTML =
      '<h2>Direct chat · Separate checkpoint</h2><p>' +
      chat.train.toLocaleString() + ' training examples · ' + chat.dev.toLocaleString() +
      ' validation examples</p><p>Response loss fell from <b>' + chat.initial.toFixed(3) +
      '</b> to <b>' + chat.loss.toFixed(3) + '</b> at update ' + chat.step.toLocaleString() +
      '.</p><p class="muted">The model saw the correct earlier words when predicting each reply token. ' +
      'A live conversation can still contain factual errors.</p>'
    $('models').querySelector('.stats').after(panel)
  }
  const validation = state.experiments?.validation
  if (validation) {
    const { base, sft, examples } = validation
    const panel = document.createElement('div')
    panel.className = 'card'
    panel.style.marginBottom = '20px'
    panel.innerHTML =
      '<h2>Full validation · Savant 100M</h2><p class="muted">The selected base model predicted ' +
      base.overall.targets.toLocaleString() +
      ' held-out tokens. The training curves show smaller validation samples.</p>' +
      '<table><tr><th>Source</th><th>Loss</th><th>Perplexity</th></tr>' +
      [
        ['FineWeb', base.web],
        ['Wikipedia', base.wiki],
        ['Research papers', base.papers],
        ['Combined', base.overall],
      ]
        .map(
          ([name, row]) =>
            '<tr><td>' +
            name +
            '</td><td>' +
            row.loss.toFixed(3) +
            '</td><td>' +
            row.perplexity.toFixed(2) +
            '</td></tr>',
        )
        .join('') +
      '</table><p>On ' +
      examples.toLocaleString() +
      ' QASPER development examples, response loss fell from <b>' +
      base.dev.loss.toFixed(3) +
      '</b> before instruction tuning to <b>' +
      sft.dev.loss.toFixed(3) +
      '</b> at the selected update ' +
      sft.step +
      '.</p><p class="muted">Lower loss means the model assigned more probability to the reference text. Check answers against the source passages.</p>'
    $('models').querySelector('.stats').after(panel)
  }
  const a = state.experiments?.answers,
    q = state.experiments?.quotes
  const pct = (x) => (100 * x).toFixed(1) + '%'
  if (a) {
    const panel = document.createElement('div')
    panel.className = 'card'
    panel.style.marginTop = '20px'
    panel.innerHTML =
      '<h2>Answer evaluation</h2><p class="muted">' +
      esc(state.paper_model || state.model) +
      ' · ' +
      a.questions +
      ' answerable development questions. Word F1 measures overlap with a reference answer. A citation can point to an unrelated passage even when its ID is valid.</p>' +
      '<table><tr><th>Model drafts</th><th>Word F1</th><th>Empty or abstained</th><th>Valid source IDs</th></tr><tr><td>Greedy decoding</td><td>' +
      a.draft_f1.toFixed(3) +
      '</td><td>' +
      pct(a.abstained_or_empty) +
      '</td><td>' +
      pct(a.citation_ids_in_range) +
      '</td></tr></table>'
    if (q)
      panel.innerHTML +=
        '<p class="muted">A single sentence matched annotated evidence for ' +
        pct(q.retriever_hit) +
        ' of questions using the retriever and ' +
        pct(q.model_hit) +
        ' when Savant scored up to four candidate quotes.</p>'
    $('models').append(panel)
  }
  const e = state.retrieval
  if (e)
    $('models').innerHTML +=
      '<div class="card" style="margin-top:20px"><h2>Evidence retrieval</h2><p class="muted">' +
      e.questions +
      ' questions across ' +
      e.papers.length +
      ' development papers. A hit requires a match with a human evidence annotation. This measures retrieval only.</p><table><tr><th>Retriever</th><th>Hit @ 1</th><th>Hit @ 3</th><th>MRR @ 3</th></tr>' +
      ['lexical', 'hybrid']
        .map(
          (k) =>
            '<tr><td>' +
            (k === 'lexical' ? 'Keyword search' : 'With MiniLM') +
            '</td><td>' +
            (100 * e[k].hit_at_1).toFixed(1) +
            '%</td><td>' +
            (100 * e[k].hit_at_3).toFixed(1) +
            '%</td><td>' +
            e[k].mrr_at_3.toFixed(3) +
            '</td></tr>',
        )
        .join('') +
      '</table></div>'
}

// The 4 bits give the row number in each learned truth table
function gates() {
  const idx = parseInt(bits.join(''), 2)
  $('gates').innerHTML =
    '<div class="hero"><div class="label">Assignment 3 · Neural networks</div><h1>Logic gates</h1><p>Change any of the four inputs. Each gate has its own trained network with ten hidden ReLU units.</p></div><div class="grid"><div class="card"><h2>Input bits</h2><div class="bits">' +
    bits
      .map(
        (b, i) =>
          '<button aria-label="Toggle input ' +
          (i + 1) +
          '" aria-pressed="' +
          !!b +
          '" class="bit ' +
          (b ? 'on' : '') +
          '">' +
          b +
          '</button>',
      )
      .join('') +
    '</div><h3>4 inputs → 10 hidden units → 1 output</h3><svg class="graph" id="net" viewBox="0 0 300 238"></svg><p class="muted">The accuracy is measured on all 16 training combinations. It tests whether the network learned the truth table.</p></div><div class="card"><h2>Network predictions</h2><table><tr><th>Gate</th><th>Target</th><th>Predicted</th><th>Fit</th></tr>' +
    Object.entries(state.gates)
      .map(
        ([name, g]) =>
          '<tr><td>' +
          name +
          '</td><td>' +
          g.actual[idx] +
          '</td><td><b class="pill">' +
          g.predicted[idx] +
          '</b></td><td>' +
          Math.round(100 * g.accuracy) +
          '%</td></tr>',
      )
      .join('') +
    '</table></div></div>'
  const nodes = [4, 10, 1].map((n, i) =>
    Array.from({ length: n }, (_, j) => [30 + 120 * i, (238 * (j + 1)) / (n + 1)]),
  )
  $('net').innerHTML =
    nodes
      .slice(0, 2)
      .map((a, i) =>
        a
          .map(([x, y]) =>
            nodes[i + 1]
              .map(
                ([u, v]) =>
                  '<line x1="' +
                  x +
                  '" y1="' +
                  y +
                  '" x2="' +
                  u +
                  '" y2="' +
                  v +
                  '" stroke="#dbe6de"/>',
              )
              .join(''),
          )
          .join(''),
      )
      .join('') +
    nodes
      .flat()
      .map(
        ([x, y], i) =>
          '<circle cx="' +
          x +
          '" cy="' +
          y +
          '" r="7" fill="' +
          (i < 4 && !bits[i] ? '#c6d6d0' : '#19775f') +
          '"/>',
      )
      .join('')
  document.querySelectorAll('.bit').forEach(
    (b, i) =>
      (b.onclick = () => {
        bits[i] = 1 - bits[i]
        gates()
        document.querySelectorAll('.bit')[i].focus()
      }),
  )
}

// Direct chat opens without indexing the paper or running MiniLM
;(async () => {
  state = await api('info')
  if (state.demo) {
    document.querySelector('.cpu-option').style.display = 'none'
    $('rank').closest('label').hidden = true
    $('rank').checked = false
    $('modelToggle').style.display = 'none'
    document.querySelector('.foot').textContent = 'Runs in your browser · Your PDF stays on your device.'
    $('upload').title = 'Text-based PDFs up to 60 pages and 28,000 tokens. Your document stays in this tab.'
    $('upload').innerHTML = '<b>＋</b> Open a PDF'
  }
  renderModel(state)
  lab()
  gates()
  if (location.hash === '#chat') {
    library()
    if (!state.loaded) $('cpuMode').checked = true
    selectMode(true)
  } else await openPaper(state.papers[0].id)
})().catch(problem)
