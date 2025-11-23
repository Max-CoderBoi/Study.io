import * as dotenv from "dotenv";
dotenv.config();

import fs from 'fs';
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { Pinecone } from "@pinecone-database/pinecone";
import { PineconeStore } from "@langchain/pinecone";

async function indexDocument() {
  try {
    // Try both lowercase and uppercase versions
    let PDF_PATH = "./Dsa.pdf";
    
    if (!fs.existsSync(PDF_PATH)) {
      PDF_PATH = "./dsa.pdf";
      if (!fs.existsSync(PDF_PATH)) {
        console.error(" PDF not found!");
        console.log("   Looked for: Dsa.pdf and dsa.pdf");
        console.log("   Make sure your PDF is in:", process.cwd());
        return;
      }
    }
    
    console.log(" Loading PDF from:", PDF_PATH);
    const pdfLoader = new PDFLoader(PDF_PATH);
    const rawDocs = await pdfLoader.load();
    console.log("✓ PDF Loaded:", rawDocs.length, "pages");

    if (rawDocs.length === 0) {
      console.error(" PDF has no pages or couldn't be read");
      return;
    }

    // Check content
    const totalChars = rawDocs.reduce((sum, doc) => sum + doc.pageContent.length, 0);
    console.log("  Total characters:", totalChars.toLocaleString());
    
    if (totalChars < 100) {
      console.warn("  Warning: PDF seems very short or empty");
      return;
    }

    console.log("\n  Splitting into chunks...");
    const textSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
      chunkOverlap: 200,
    });

    const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
    console.log("✓ Created", chunkedDocs.length, "chunks");

    // Show sample
    console.log("\n Sample chunk preview:");
    console.log("  ", chunkedDocs[0].pageContent.slice(0, 150).replace(/\n/g, ' ') + "...");

    console.log("\n Initializing embeddings (Google text-embedding-004)...");
    const embeddings = new GoogleGenerativeAIEmbeddings({
      apiKey: process.env.GEMINI_API_KEY,
      model: "text-embedding-004",
    });
    console.log("✓ Embedding model ready");
    console.log("  Model dimension: 768");

    console.log("\n Connecting to Pinecone index:", process.env.PINECONE_INDEX_NAME);
    const pinecone = new Pinecone({
      apiKey: process.env.PINECONE_API_KEY,
    });

    const index = pinecone.Index(process.env.PINECONE_INDEX_NAME);
    
    // Check current state and dimension
    const statsBefore = await index.describeIndexStats();
    console.log("✓ Connected");
    console.log("  Index dimension:", statsBefore.dimension);
    console.log("  Current vectors in index:", statsBefore.totalRecordCount);
    
    // Verify dimension match
    if (statsBefore.dimension !== 768) {
      console.error("\n❌ DIMENSION MISMATCH!");
      console.error("  Your index expects:", statsBefore.dimension, "dimensions");
      console.error("  Google embeddings produce: 768 dimensions");
      console.error("\n💡 Solutions:");
      console.error("  1. Create a new Pinecone index with 768 dimensions");
      console.error("  2. Update PINECONE_INDEX_NAME in .env to the new index");
      console.error("\n  Go to: https://app.pinecone.io/");
      return;
    }

    console.log("\n⬆ Uploading chunks to Pinecone...");
    console.log("  Namespace: 'dsa-notes'");
    console.log("  This will take a few minutes for", chunkedDocs.length, "chunks...");
    
    const startTime = Date.now();
    
    await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
      pineconeIndex: index,
      namespace: "dsa-notes",
      maxConcurrency: 5,
    });

    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    console.log(`✓ Upload completed in ${elapsed}s`);

    // Verify
    console.log("\n Verifying upload...");
    await new Promise(resolve => setTimeout(resolve, 2000)); // Wait for indexing
    
    const statsAfter = await index.describeIndexStats();
    console.log("  Total vectors in index:", statsAfter.totalRecordCount);
    
    if (statsAfter.namespaces?.['dsa-notes']) {
      console.log("  Vectors in 'dsa-notes' namespace:", statsAfter.namespaces['dsa-notes'].recordCount);
    }

    console.log("\n SUCCESS! Your DSA knowledge base is ready!");
    console.log("   Run: node context.js");
    console.log("   Try asking: 'what is binary search'");

  } catch (error) {
    console.error("\n Indexing Failed!");
    console.error("Error:", error.message);
    
    if (error.message.includes("PDF")) {
      console.log("\n PDF loading failed. Possible issues:");
      console.log("   - PDF is corrupted");
      console.log("   - PDF is password protected");
      console.log("   - PDF has no readable text (scanned images)");
    } else if (error.message.includes("UNAUTHENTICATED") || error.message.includes("401")) {
      console.log("\n Authentication failed. Check your API keys in .env");
    } else if (error.message.includes("not found") || error.message.includes("404")) {
      console.log("\n Index not found. Check PINECONE_INDEX_NAME in .env");
      console.log("   Current value:", process.env.PINECONE_INDEX_NAME);
    } else if (error.message.includes("429")) {
      console.log("\n Rate limit hit. Wait a few seconds and try again.");
    }
    
    console.error("\nFull error:", error);
  }
}

console.log(" Starting PDF indexing process...\n");
indexDocument();