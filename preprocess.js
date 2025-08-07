// preprocess.js
const fs = require('fs');
const axios = require('axios');
require('dotenv').config();

const apiKey = process.env.GEMINI_API_KEY;
// Note: We use a specific model for embeddings.
const embeddingModel = 'text-embedding-004'; 
const url = `https://generativelanguage.googleapis.com/v1beta/models/${embeddingModel}:embedContent?key=${apiKey}`;

// Function to get embedding for a text chunk
async function getEmbedding(text) {
    try {
        const response = await axios.post(url, {
            model: `models/${embeddingModel}`,
            content: {
                parts: [{ text: text }]
            }
        });
        return response.data.embedding.values;
    } catch (error) {
        console.error('Error getting embedding:', error.response ? error.response.data : error.message);
        return null;
    }
}

// Main function to process the data
async function createKnowledgeBase() {
    console.log('Starting knowledge base creation...');
    const fileContent = fs.readFileSync('company_data.txt', 'utf-8');
    
    // Split the text file into Q&A chunks
    const chunks = fileContent.split('\n\n').filter(chunk => chunk.trim() !== '');
    
    const knowledgeBase = [];

    for (const chunk of chunks) {
        console.log(`Processing chunk: "${chunk.substring(0, 30)}..."`);
        const embedding = await getEmbedding(chunk);
        if (embedding) {
            knowledgeBase.push({
                text: chunk,
                embedding: embedding
            });
        }
        // A small delay to respect API rate limits during this one-time process
        await new Promise(resolve => setTimeout(resolve, 2000)); 
    }

    fs.writeFileSync('knowledge_base.json', JSON.stringify(knowledgeBase, null, 2));
    console.log('Knowledge base created successfully: knowledge_base.json');
}

createKnowledgeBase();
