// The demo reads PDF files in this tab and sends only text for indexing
import { getDocument, GlobalWorkerOptions } from '/pdf.min.mjs'
GlobalWorkerOptions.workerSrc = '/pdf.worker.min.mjs'

export async function readPDF(file) {
  if (file.size > 25 * 1024 * 1024) throw Error('Use a PDF under 25 MB.')
  const task = getDocument({ data: new Uint8Array(await file.arrayBuffer()), isEvalSupported: false })
  try {
    const doc = await task.promise
    if (doc.numPages > 60) throw Error('Use a paper with at most 60 pages for this demo.')
    const { info } = await doc.getMetadata()
    const pages = []
    let size = 0
    for (let n = 1; n <= doc.numPages; n++) {
      const page = await doc.getPage(n)
      const text = await page.getTextContent()
      const value = text.items.map(item => (item.str || '') + (item.hasEOL ? '\n' : ' ')).join('').trim()
      size += value.length
      if (size > 110000) throw Error('Use a shorter paper for the online demo.')
      pages.push(value)
      page.cleanup()
    }
    if (!pages.some(Boolean)) throw Error('This PDF needs OCR. Use a PDF containing selectable text.')
    return { title: info.Title || '', author: info.Author || '', pages }
  } finally {
    await task.destroy()
  }
}
