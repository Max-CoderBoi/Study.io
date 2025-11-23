import * as dotenv from 'dotenv';
dotenv.config();
import readlineSync from 'readline-sync';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';

if (!process.env.GEMINI_API_KEY) {
  console.error("GEMINI_API_KEY not found in .env file");
  process.exit(1);
}

const ai = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const History = [];

async function transformQuery(question, retries = 0) {
  History.push({
    role: 'user',
    parts: [{ text: question }]
  });

  try {
    const response = await ai.getGenerativeModel({ model: "gemini-2.0-flash" })
      .generateContent({
        contents: History,
        systemInstruction: `Rewrite the follow-up question into a complete standalone question. Output ONLY the rewritten question.`
      });

    History.pop();
    return response.response.text();
  } catch (err) {
    console.error("Transform Query Error:", err.message);
    
    if (err.status === 429 && retries < 1) {
      console.log("Rate limit hit, waiting 5s...");
      await new Promise(res => setTimeout(res, 5000));
      return transformQuery(question, retries + 1);
    }
    
    History.pop();
    return question;
  }
}

async function chatting(question, retries = 0) {
  const rewrittenQuery = await transformQuery(question);
  console.log("Query:", rewrittenQuery);

  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'text-embedding-004',
  });

  let queryVector;
  try {
    queryVector = await embeddings.embedQuery(rewrittenQuery);
  } catch (err) {
    console.error("Embedding Error:", err.message);
    return;
  }

  const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
  const index = pinecone.Index(process.env.PINECONE_INDEX_NAME);

  console.log("Searching in 'dsa-notes' namespace...");
  const searchResults = await index.namespace('dsa-notes').query({
    topK: 5,
    vector: queryVector,
    includeMetadata: true,
  });
  
  console.log("Found", searchResults.matches.length, "matches");
  if (searchResults.matches.length > 0) {
    console.log("Best match score:", searchResults.matches[0].score.toFixed(4));
  }

  const context = searchResults.matches
    .map(m => m.metadata?.text || '')
    .filter(Boolean)
    .join("\n\n---\n\n")
    .slice(0, 8000);

  if (!context.trim()) {
    console.log("No relevant context found in search results");
    History.pop();
    return;
  }

  console.log("Context retrieved:", context.length, "chars");

  History.push({
    role: 'user',
    parts: [{ text: rewrittenQuery }]
  });

  try {
    const response = await ai.getGenerativeModel({ model: "gemini-2.0-flash" })
      .generateContent({
        contents: History,
        systemInstruction: `
          You are a DSA tutor. Only answer from the given context.
          If not available, say: "I could not find the answer in the provided document."

          Context: ${context}
        `
      });

    const answer = response.response.text();
    History.push({ role: 'model', parts: [{ text: answer }] });

    console.log("\nAnswer:\n" + answer + "\n");

  } catch (err) {
    if (err.status === 429 && retries < 2) {
      console.log("Rate limit hit! Waiting 5s...");
      await new Promise(res => setTimeout(res, 5000));
      return chatting(question, retries + 1);
    }
    console.error("Chat error:", err.message);
  }
}

async function main() {
  console.log("DSA Tutor Ready! Type 'exit' to quit.\n");
  
  while (true) {
    const question = readlineSync.question("Ask me anything: ");
    
    if (question.toLowerCase() === 'exit') {
      console.log("Goodbye!");
      break;
    }
    
    if (!question.trim()) continue;
    
    await chatting(question);
  }
}

main();