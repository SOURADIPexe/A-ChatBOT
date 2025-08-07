// server.js
const express = require('express');
const path = require('path');
const axios = require('axios');
const fs = require('fs');
require('dotenv').config();

const app = express();
const port = 3000;

// --- RAG Helper Functions ---
const knowledgeBase = JSON.parse(fs.readFileSync('knowledge_base.json', 'utf-8'));
const embeddingCache = new Map();

function cosineSimilarity(vecA, vecB) {
    let dotProduct = 0.0;
    let normA = 0.0;
    let normB = 0.0;
    for (let i = 0; i < vecA.length; i++) {
        dotProduct += vecA[i] * vecB[i];
        normA += vecA[i] * vecA[i];
        normB += vecB[i] * vecB[i];
    }
    if (normA === 0 || normB === 0) return 0;
    return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function getQueryEmbedding(text) {
    if (embeddingCache.has(text)) {
        return embeddingCache.get(text);
    }
    const apiKey = process.env.GEMINI_API_KEY;
    const embeddingModel = 'text-embedding-004';
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${embeddingModel}:embedContent?key=${apiKey}`;
    try {
        const response = await axios.post(url, {
            model: `models/${embeddingModel}`,
            content: { parts: [{ text }] }
        });
        const embedding = response.data.embedding.values;
        embeddingCache.set(text, embedding);
        return embedding;
    } catch (error) {
        console.error('Error getting query embedding:', error.message);
        return null;
    }
}

async function findRelevantContext(query) {
    const queryEmbedding = await getQueryEmbedding(query);
    if (!queryEmbedding) return null;

    let bestMatch = null;
    let highestSimilarity = -1;

    for (const entry of knowledgeBase) {
        const similarity = cosineSimilarity(queryEmbedding, entry.embedding);
        if (similarity > highestSimilarity) {
            highestSimilarity = similarity;
            bestMatch = entry.text;
        }
    }

    const relevanceThreshold = 0.4;
    return highestSimilarity > relevanceThreshold ? bestMatch : null;
}

// --- Express App Setup ---
app.use(express.json());
app.set('view engine', 'ejs');
app.set('views', path.join(__dirname, 'views'));
app.use(express.static(path.join(__dirname, 'public')));

app.get('/', (req, res) => {
    const initialMessages = [
        { id: 1, text: "Hello! I'm the official assistant for STPI Guwahati. How can I help you today?", sender: 'bot' },
    ];
    res.render('index', { messages: initialMessages });
});

// The optimized chat endpoint with a single Gemini API call for generation
app.post('/chat', async (req, res) => {
    const userMessage = req.body.message;
    const apiKey = process.env.GEMINI_API_KEY;
    const chatModel = 'gemini-1.5-flash-latest';
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${chatModel}:generateContent?key=${apiKey}`;

    try {
        // Step 1: Handle simple greetings locally to avoid API calls
        const lowerCaseMessage = userMessage.toLowerCase().trim();
        const smallTalk = {
            "hi": "Hello there! How can I assist you?",
            "hello": "Hello! What can I help you with today?",
            "thanks": "You're welcome! Is there anything else I can help with?",
            "thank you": "You're most welcome! Let me know if you have any other questions.",
            "bye": "Goodbye! Have a great day."
        };

        if (smallTalk[lowerCaseMessage]) {
            return res.json({ reply: smallTalk[lowerCaseMessage] });
        }

        // Step 2: Retrieve relevant context
        const context = await findRelevantContext(userMessage);

        // Step 3: Construct a single, powerful prompt for the Gemini API
        const prompt = `You are a friendly and helpful assistant for STPI Guwahati. Your tone should be welcoming and professional. Your goal is to answer the user's question.

        Here is some relevant context from the knowledge base:
        "${context ? context : 'No relevant information found.'}"

        Based on the context and the user's message, please follow these rules:
        1. If the user's message is a simple conversational acknowledgment or expression (e.g., "okay", "wow", "I see", "great"), provide a very short, friendly acknowledgment and prompt them for the next question (e.g., "Great! What's next?" or "Perfect, is there anything else I can help with?") also donot repeat same response try different tone.
        2. If the user's message is a question and the provided context contains the answer, use only the context to answer the question directly. Do not invent information.
        3. If the user's message is a question but the context does not contain the answer, say "I'm sorry, I don't have information on that specific topic. Is there something else I can help with?".
        4. If the context is empty or irrelevant and the message is not a simple expression, use rule #3.

        User's Message: "${userMessage}"`;

        // Step 4: Make a single API call to generate the final response
        const response = await axios.post(url, {
            contents: [{ parts: [{ text: prompt }] }]
        }, {
            headers: { 'Content-Type': 'application/json' }
        });

        const botResponse = response.data.candidates[0].content.parts[0].text;
        res.json({ reply: botResponse.trim() });

    } catch (error) {
        console.error('Error in /chat endpoint:', error.response ? error.response.data : error.message);
        res.status(500).json({ error: 'Failed to get a response from the AI.' });
    }
});

app.listen(port, () => {
    console.log(`Server running at http://localhost:${port}`);
});