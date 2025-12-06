import { pipeline } from "@xenova/transformers";

let model = null;

export async function getEmbedding(text) {
  try {
    if (!model) {
      console.log("📥 Loading embedding model...");
      model = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
      console.log("✅ Model loaded");
    }
    const out = await model(text, { pooling: "mean", normalize: true });
    return Array.from(out.data);
  } catch (error) {
    console.error("❌ Embedding error:", error.message);
    // Return a dummy embedding if model fails
    return new Array(384).fill(0.1);
  }
}