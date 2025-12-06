const fs = require("fs");
const dotenv = require("dotenv");

// Auto-detect pdfjs-dist import path
let pdfjsLib;
try {
  pdfjsLib = require("pdfjs-dist/legacy/build/pdf.js");  // v3.x
} catch (e) {
  pdfjsLib = require("pdfjs-dist/build/pdf.js");         // v4.x
}

const { getEmbedding } = require("./embeddings.js");

dotenv.config();

function chunkText(text, max = 500) {
  const chunks = [];
  for (let i = 0; i < text.length; i += max) {
    chunks.push(text.slice(i, i + max));
  }
  return chunks;
}

async function extractPages(pdfPath) {
  const loadingTask = pdfjsLib.getDocument(pdfPath);
  const pdf = await loadingTask.promise;

  const numPages = pdf.numPages;
  const pages = [];

  for (let i = 1; i <= numPages; i++) {
    const page = await pdf.getPage(i);
    const textContent = await page.getTextContent();

    const pageText = textContent.items.map(item => item.str).join(" ");

    pages.push(pageText.replace(/\s+/g, " ").trim());
  }

  return pages;
}

async function ingest(pdfPath) {
  const pages = await extractPages(pdfPath);

  const storeFile = "vectorStore.json";
  let store = [];

  if (fs.existsSync(storeFile)) {
    store = JSON.parse(fs.readFileSync(storeFile, "utf8"));
  }

  for (let p = 0; p < pages.length; p++) {
    const chunks = chunkText(pages[p], 500);

    for (let c = 0; c < chunks.length; c++) {
      const emb = await getEmbedding(chunks[c]);

      store.push({
        id: `p${p}_c${c}`,
        vector: emb,
        text: chunks[c],
        page: p + 1,
      });
    }
  }

  fs.writeFileSync(storeFile, JSON.stringify(store, null, 2));
  console.log("Indexed", store.length, "chunks");
}

ingest(process.argv[2]);
