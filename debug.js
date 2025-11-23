import * as dotenv from 'dotenv';
dotenv.config();
import { Pinecone } from '@pinecone-database/pinecone';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';

async function debugPinecone() {
  try {
    console.log("🔍 Starting Pinecone Diagnostics...\n");

    // 1. Check environment variables
    console.log("📋 Environment Check:");
    const hasApiKey = !!process.env.PINECONE_API_KEY;
    const hasIndexName = !!process.env.PINECONE_INDEX_NAME;
    const hasGemini = !!process.env.GEMINI_API_KEY;
    
    console.log("  PINECONE_API_KEY:", hasApiKey ? "✓ Present" : "✗ Missing");
    console.log("  PINECONE_INDEX_NAME:", process.env.PINECONE_INDEX_NAME || "✗ Missing");
    console.log("  GEMINI_API_KEY:", hasGemini ? "✓ Present" : "✗ Missing");
    
    if (!hasApiKey || !hasIndexName || !hasGemini) {
      console.log("\n❌ Missing required environment variables!");
      return;
    }
    console.log();

    // 2. Connect to Pinecone
    console.log("🌲 Connecting to Pinecone...");
    const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
    const index = pinecone.Index(process.env.PINECONE_INDEX_NAME);
    console.log("✓ Connected to index:", process.env.PINECONE_INDEX_NAME);

    // 3. Check index statistics
    console.log("\n📊 Fetching Index Statistics...");
    const stats = await index.describeIndexStats();
    console.log("✓ Stats retrieved");
    console.log("  Total vectors:", stats.totalRecordCount || 0);
    console.log("  Dimension:", stats.dimension || "unknown");
    
    if (stats.namespaces && Object.keys(stats.namespaces).length > 0) {
      console.log("  Namespaces found:");
      Object.entries(stats.namespaces).forEach(([ns, data]) => {
        console.log(`    - '${ns}': ${data.recordCount} vectors`);
      });
    } else {
      console.log("  Namespaces: none (using default namespace)");
    }

    if (stats.totalRecordCount === 0) {
      console.log("\n⚠️  INDEX IS EMPTY!");
      console.log("   Your Pinecone index has no vectors.");
      console.log("   You need to run: node index.js");
      console.log("   Make sure dsa.pdf exists in the same directory.");
      return;
    }

    // 4. Test embedding generation
    console.log("\n🧠 Testing Embedding Generation...");
    const embeddings = new GoogleGenerativeAIEmbeddings({
      apiKey: process.env.GEMINI_API_KEY,
      model: 'text-embedding-004',
    });

    const testQuery = "What is binary search?";
    console.log(`  Query: "${testQuery}"`);
    const queryVector = await embeddings.embedQuery(testQuery);
    console.log("✓ Embedding generated");
    console.log("  Dimension:", queryVector.length);

    // 5. Test query WITH namespace 'dsa-notes'
    console.log("\n🔍 Test 1: Querying with namespace 'dsa-notes'...");
    try {
      const resultsWithNS = await index.namespace('dsa-notes').query({
        topK: 3,
        vector: queryVector,
        includeMetadata: true,
      });

      console.log("  Results found:", resultsWithNS.matches.length);
      if (resultsWithNS.matches.length > 0) {
        console.log("  ✓ DATA FOUND!");
        console.log("  Top match score:", resultsWithNS.matches[0].score.toFixed(4));
        const metadataKeys = Object.keys(resultsWithNS.matches[0].metadata || {});
        console.log("  Metadata keys:", metadataKeys.join(", "));
        
        const text = resultsWithNS.matches[0].metadata?.text || 
                     resultsWithNS.matches[0].metadata?.pageContent ||
                     "no text field found";
        console.log("  Sample content:", text.slice(0, 150) + "...");
      } else {
        console.log("  ✗ No results in 'dsa-notes' namespace");
      }
    } catch (err) {
      console.log("  ✗ Error querying namespace:", err.message);
    }

    // 6. Test query WITHOUT namespace (default)
    console.log("\n🔍 Test 2: Querying default namespace...");
    try {
      const resultsNoNS = await index.query({
        topK: 3,
        vector: queryVector,
        includeMetadata: true,
      });

      console.log("  Results found:", resultsNoNS.matches.length);
      if (resultsNoNS.matches.length > 0) {
        console.log("  ✓ DATA FOUND!");
        console.log("  Top match score:", resultsNoNS.matches[0].score.toFixed(4));
        const metadataKeys = Object.keys(resultsNoNS.matches[0].metadata || {});
        console.log("  Metadata keys:", metadataKeys.join(", "));
        
        const text = resultsNoNS.matches[0].metadata?.text || 
                     resultsNoNS.matches[0].metadata?.pageContent ||
                     "no text field found";
        console.log("  Sample content:", text.slice(0, 150) + "...");
      } else {
        console.log("  ✗ No results in default namespace");
      }
    } catch (err) {
      console.log("  ✗ Error querying default:", err.message);
    }

    // 7. Final recommendations
    console.log("\n" + "=".repeat(60));
    console.log("💡 DIAGNOSIS:");
    console.log("=".repeat(60));
    
    if (stats.totalRecordCount === 0) {
      console.log("❌ Your index is empty. Run 'node index.js' to populate it.");
    } else if (stats.namespaces && stats.namespaces['dsa-notes']) {
      console.log("✓ Data exists in 'dsa-notes' namespace");
      console.log("  → Your context.js should use: index.namespace('dsa-notes').query(...)");
    } else {
      console.log("✓ Data exists in default namespace");
      console.log("  → Your context.js should use: index.query(...) WITHOUT namespace");
    }

  } catch (error) {
    console.error("\n❌ Fatal Error:", error.message);
    console.error("\nFull error:", error);
    
    if (error.message.includes("not found")) {
      console.log("\n💡 The index name in your .env might be wrong.");
      console.log("   Check your Pinecone dashboard for the correct name.");
    } else if (error.message.includes("UNAUTHENTICATED")) {
      console.log("\n💡 Your Pinecone API key might be invalid.");
    }
  }
}

console.log("Starting diagnostics...\n");
debugPinecone().then(() => {
  console.log("\n✅ Diagnostics complete!");
}).catch(err => {
  console.error("❌ Unhandled error:", err);
});