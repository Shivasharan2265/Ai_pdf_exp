// ============================================================
// server.js — PDF Q&A System with FIXED Chunking
// ============================================================

const express = require("express");
const bodyParser = require("body-parser");
const cors = require("cors");
const fs = require("fs");
const path = require("path");
const multer = require("multer");
const pdfjsLib = require("pdfjs-dist/legacy/build/pdf.js");
const { getEmbedding } = require("./embeddings.js");

// ============================================================
// Configuration
// ============================================================

const PORT = process.env.PORT;
const GROQ_API_KEY = process.env.GROQ_API_KEY;
const SIMILARITY_THRESHOLD = parseFloat(process.env.SIMILARITY_THRESHOLD) || 0.25;

// ============================================================
// GROQ AI Helper - FIXED VERSION
// ============================================================

async function queryGroq(prompt, context) {
  try {
    const response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${GROQ_API_KEY}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
      model: 'llama-3.1-8b-instant',

        messages: [
          {
            role: 'system',
            content: 'You are a physics expert. Extract ONLY the requested information from the context. Return concise answers. For formulas, use LaTeX format like λ = h/√(3mkT).'
          },
          {
            role: 'user',
            content: `${prompt}\n\nContext from textbook:\n${context}`
          }
        ],
        temperature: 0.1,
        max_tokens: 200
      })
    });

    const data = await response.json();
    
    // FIXED: Check if choices exists and has data
    if (!data.choices || data.choices.length === 0) {
      console.error('GROQ API returned no choices:', data);
      return null;
    }
    
    if (!data.choices[0].message || !data.choices[0].message.content) {
      console.error('GROQ API returned invalid message format:', data.choices[0]);
      return null;
    }
    
    return data.choices[0].message.content.trim();
  } catch (error) {
    console.error('Groq API error:', error);
    return null;
  }
}

// ============================================================
// File Upload Configuration
// ============================================================

const upload = multer({
  dest: "uploads/",
  fileFilter: (req, file, cb) => {
    if (file.mimetype !== "application/pdf") {
      return cb(new Error("Only PDF files are allowed"));
    }
    cb(null, true);
  },
  limits: {
    fileSize: 50 * 1024 * 1024
  }
});

// ============================================================
// Vector Store Management
// ============================================================

const VECTOR_STORE_FILE = path.join(__dirname, "vectorStore.json");
const PDF_METADATA_FILE = path.join(__dirname, "pdfMetadata.json");

function saveVectorStore(store) {
  fs.writeFileSync(VECTOR_STORE_FILE, JSON.stringify(store, null, 2));
}

function loadVectorStore() {
  if (!fs.existsSync(VECTOR_STORE_FILE)) return [];
  try {
    return JSON.parse(fs.readFileSync(VECTOR_STORE_FILE, "utf8"));
  } catch {
    return [];
  }
}

function savePDFMetadata(metadata) {
  fs.writeFileSync(PDF_METADATA_FILE, JSON.stringify(metadata, null, 2));
}

function loadPDFMetadata() {
  if (!fs.existsSync(PDF_METADATA_FILE)) return { totalPages: 0, topics: [] };
  try {
    return JSON.parse(fs.readFileSync(PDF_METADATA_FILE, "utf8"));
  } catch {
    return { totalPages: 0, topics: [] };
  }
}

// ============================================================
// Cosine Similarity Calculation
// ============================================================

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function norm(a) {
  return Math.sqrt(a.reduce((s, v) => s + v * v, 0));
}

function cosineSim(a, b) {
  if (!a || !b || a.length !== b.length) return -1;
  const na = norm(a), nb = norm(b);
  if (na === 0 || nb === 0) return -1;
  return dot(a, b) / (na * nb);
}

// ============================================================
// SIMPLIFIED PDF Text Extraction
// ============================================================

async function extractPageTexts(pdfPath) {
  try {
    const loadingTask = pdfjsLib.getDocument({ 
      url: pdfPath,
      verbosity: 0
    });
    const pdf = await loadingTask.promise;
    const totalPages = pdf.numPages;
    
    console.log(`📚 Extracting ${totalPages} pages...`);

    const pages = [];

    for (let i = 1; i <= totalPages; i++) {
      const page = await pdf.getPage(i);
      const content = await page.getTextContent();
      
      // SIMPLIFIED: Just get all text
      let text = content.items.map(item => item.str).join(' ');
      
      // Basic cleaning
      text = text.replace(/\s+/g, ' ').trim();
      pages.push(text);
      
      // Progress indicator
      if (i % 20 === 0 || i === totalPages) {
        console.log(`  Extracted ${i}/${totalPages} pages`);
      }
    }

    return { pages, totalPages };
  } catch (error) {
    console.error('PDF extraction error:', error);
    throw error;
  }
}

// ============================================================
// SIMPLE Chunking - Fixed to create MORE chunks
// ============================================================

function createContentChunks(pageText, pageNum) {
  const chunks = [];
  
  // Split by sentences first
  const sentences = pageText.split(/(?<=[.!?])\s+/);
  
  let currentChunk = "";
  let chunkId = 0;
  
  for (const sentence of sentences) {
    const trimmed = sentence.trim();
    if (!trimmed || trimmed.length < 10) continue;
    
    // If adding this sentence would make chunk too big, or we have a decent size
    if (currentChunk.length + trimmed.length > 500 || 
        (currentChunk.length > 100 && trimmed.length > 100)) {
      
      if (currentChunk.length > 30) {
        chunks.push({
          text: currentChunk.trim(),
          page: pageNum,
          chunkId: chunkId++
        });
      }
      currentChunk = trimmed;
    } else {
      currentChunk += (currentChunk ? " " : "") + trimmed;
    }
  }
  
  // Add the last chunk
  if (currentChunk.length > 30) {
    chunks.push({
      text: currentChunk.trim(),
      page: pageNum,
      chunkId: chunkId++
    });
  }
  
  return chunks;
}

// ============================================================
// PDF Processing Pipeline - SIMPLIFIED
// ============================================================

async function processPDF(pdfPath) {
  console.log("🔄 Processing PDF...");
  
  const { pages, totalPages } = await extractPageTexts(pdfPath);
  const store = [];
  
  for (let p = 0; p < pages.length; p++) {
    const chunks = createContentChunks(pages[p], p + 1);
    
    for (const chunk of chunks) {
      // Skip only very short chunks
      if (chunk.text.length < 30) continue;
      
      try {
        const vector = await getEmbedding(chunk.text);
        
        store.push({
          id: `p${p + 1}_c${chunk.chunkId}`,
          page: chunk.page,
          chunkId: chunk.chunkId,
          text: chunk.text,
          vector,
          length: chunk.text.length
        });
      } catch (error) {
        console.error(`Error embedding chunk p${p + 1}:`, error.message);
        // Continue with other chunks
      }
    }
    
    // Progress update
    if ((p + 1) % 20 === 0 || (p + 1) === pages.length) {
      console.log(`  Processed page ${p + 1}/${pages.length} (${store.length} chunks)`);
    }
  }
  
  // Save metadata
  const metadata = {
    totalPages,
    processedDate: new Date().toISOString(),
    totalChunks: store.length
  };
  
  savePDFMetadata(metadata);
  saveVectorStore(store);
  
  console.log(`✅ PDF processed: ${totalPages} pages → ${store.length} chunks`);
  return { store, metadata };
}

// ============================================================
// SIMPLIFIED Answer Generation - No GROQ for syllabus check
// ============================================================

async function generateAnswer(question, relevantChunks) {
  // SIMPLIFIED: Just check similarity threshold
  if (relevantChunks.length === 0) {
    return "Out of the Syllabus";
  }
  
  const topScore = relevantChunks[0]?.similarity || 0;
  if (topScore < 0.3) { // Lower threshold
    return "Out of the Syllabus";
  }
  
  // If we have good matches, use GROQ for answer
  const context = relevantChunks
    .slice(0, 3)
    .map(c => `[Page ${c.page}] ${c.text}`)
    .join("\n\n");
  
  const prompt = `Question: ${question}

Based on the textbook context above, provide a clear, concise answer.
Return ONLY the answer.`;
  
  const answer = await queryGroq(prompt, context);
  
  if (!answer) {
    // Fallback: return the best matching text
    return relevantChunks[0].text.substring(0, 500);
  }
  
  return answer;
}

// ============================================================
// Express Server Setup
// ============================================================

const app = express();
app.use(bodyParser.json({ limit: "10mb" }));
app.use(cors());

let vectorStore = loadVectorStore();
let pdfMetadata = loadPDFMetadata();

console.log(`📊 Loaded: ${vectorStore.length} chunks from ${pdfMetadata.totalPages || 0} pages`);

// ============================================================
// Routes
// ============================================================

// Health check
app.get("/health", (req, res) => {
  res.json({ 
    status: "ok", 
    chunks: vectorStore.length,
    pages: pdfMetadata.totalPages,
    hasPDF: vectorStore.length > 0
  });
});

// Upload PDF
app.post("/upload-pdf", upload.single("pdf"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: "No PDF file uploaded" });
    }

    console.log("📤 Uploading PDF:", req.file.originalname);
    
    const pdfPath = path.join(__dirname, req.file.path);
    const { store, metadata } = await processPDF(pdfPath);
    
    vectorStore = store;
    pdfMetadata = metadata;
    
    // Clean up uploaded file
    fs.unlinkSync(pdfPath);
    
    res.json({ 
      success: true, 
      message: "PDF processed successfully",
      pages: metadata.totalPages,
      chunks: metadata.totalChunks
    });
    
  } catch (error) {
    console.error("Upload error:", error);
    res.status(500).json({ 
      error: "Failed to process PDF", 
      details: error.message 
    });
  }
});

// Ask Question - SIMPLIFIED VERSION
app.post("/ask", async (req, res) => {
  try {
    const { question } = req.body;
    
    if (!question || typeof question !== 'string' || question.trim().length === 0) {
      return res.status(400).json({ error: "Valid question is required" });
    }
    
    if (vectorStore.length === 0) {
      return res.status(400).json({ error: "Please upload a PDF first" });
    }
    
    console.log(`❓ Question: ${question.substring(0, 100)}...`);
    
    // Get question embedding
    const qVector = await getEmbedding(question);
    
    // Find relevant chunks
    const scoredChunks = vectorStore.map(chunk => ({
      ...chunk,
      similarity: cosineSim(qVector, chunk.vector)
    }))
    .filter(chunk => chunk.similarity > 0.1) // Very low threshold to get more results
    .sort((a, b) => b.similarity - a.similarity);
    
    console.log(`🔍 Found ${scoredChunks.length} potential matches`);
    
    // Take top chunks
    const topChunks = scoredChunks.slice(0, 5);
    
    if (topChunks.length === 0) {
      return res.json({
        answer: "Out of the Syllabus",
        found: false,
        confidence: 0
      });
    }
    
    // Generate answer
    const answer = await generateAnswer(question, topChunks);
    
    // Prepare response
    const response = {
      answer,
      found: answer !== "Out of the Syllabus",
      confidence: topChunks[0]?.similarity || 0,
      totalMatches: scoredChunks.length
    };
    
    console.log(`✅ Answer ready (confidence: ${(response.confidence * 100).toFixed(1)}%)`);
    
    res.json(response);
    
  } catch (error) {
    console.error("Ask error:", error);
    res.status(500).json({ 
      error: "Failed to process question", 
      details: error.message 
    });
  }
});

// Debug endpoint: See what's in the vector store
app.get("/debug-chunks", (req, res) => {
  const page = parseInt(req.query.page) || 1;
  const limit = parseInt(req.query.limit) || 10;
  
  const chunks = vectorStore
    .filter(c => c.page === page)
    .slice(0, limit)
    .map(c => ({
      page: c.page,
      id: c.id,
      text: c.text.substring(0, 200) + (c.text.length > 200 ? "..." : ""),
      length: c.text.length
    }));
  
  res.json({
    totalChunks: vectorStore.length,
    pageChunks: chunks.length,
    chunks
  });
});

// ============================================================
// Start Server
// ============================================================

app.listen(PORT, () => {
  console.log(`
🚀 Physics Q&A Server Running
   Port: ${PORT}
   Status: ${vectorStore.length > 0 ? 'PDF Loaded' : 'Ready for PDF Upload'}
   Chunks: ${vectorStore.length}
  `);
});