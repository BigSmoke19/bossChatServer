// server.js
import express from 'express';
import cors from 'cors';
import dotenv from "dotenv";
import chatRouter from './Routes/chat.js';

dotenv.config();

const app = express();
const port = process.env.PORT || 3000;

app.use(cors());

// Middleware to parse JSON request bodies
app.use(express.json({limit: '2mb'}));

// The chat route – handles GET and POST requests
app.use("/chat", chatRouter(process.env.GROQ_API_KEY));

// Start the server
app.listen(port, () => {
  console.log(`Server running on http://localhost:${port}`);
});