import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import OpenAI from "openai";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

dotenv.config();

const app = express();
const port = process.env.PORT || 3000;
const MODEL = "gpt-5.4-mini";

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

app.use(cors());
app.use(express.json());

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const dataDir = path.join(__dirname, "data");
const stateFilePath = path.join(dataDir, "userState.json");

const defaultConversationState = {
  profile: {
    name: "Juan",
    language: "en",
    preferences: [],
    importantPeople: [],
    goals: [],
  },
  memories: [],
  relationship: {
    mood: "neutral",
    trustScore: 50,
    affectionScore: 50,
    respectScore: 50,
    unresolvedConflict: false,
    forgivenessLevel: 50,
    recentConflictCount: 0,
    lastInteractionTone: "neutral",
  },
};

const defaultRootState = {
  conversations: {},
};

function ensureDataFile() {
  if (!fs.existsSync(dataDir)) {
    fs.mkdirSync(dataDir, { recursive: true });
  }

  if (!fs.existsSync(stateFilePath)) {
    fs.writeFileSync(
      stateFilePath,
      JSON.stringify(defaultRootState, null, 2),
      "utf-8"
    );
  }
}

function loadRootState() {
  ensureDataFile();
  const raw = fs.readFileSync(stateFilePath, "utf-8");
  const parsed = JSON.parse(raw);

  if (!parsed.conversations || typeof parsed.conversations !== "object") {
    parsed.conversations = {};
  }

  return parsed;
}

function saveRootState(rootState) {
  fs.writeFileSync(stateFilePath, JSON.stringify(rootState, null, 2), "utf-8");
}

function normalizeConversationState(state) {
  if (!state.profile) state.profile = structuredClone(defaultConversationState.profile);
  if (!state.memories) state.memories = [];
  if (!state.relationship) state.relationship = structuredClone(defaultConversationState.relationship);

  state.relationship = {
    ...defaultConversationState.relationship,
    ...state.relationship,
  };

  return state;
}

function getConversationState(rootState, conversationId) {
  if (!rootState.conversations[conversationId]) {
    rootState.conversations[conversationId] = structuredClone(defaultConversationState);
  }

  rootState.conversations[conversationId] = normalizeConversationState(
    rootState.conversations[conversationId]
  );

  return rootState.conversations[conversationId];
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function analyzeTone(message) {
  const lower = message.toLowerCase();

  const rudeWords = [
    "cállate",
    "callate",
    "idiota",
    "estúpida",
    "estupida",
    "bruta",
    "tonta",
    "imbécil",
    "imbecil",
    "shut up",
    "stupid",
    "idiot",
    "dumb",
    "leave me alone",
  ];

  const kindWords = [
    "gracias",
    "te quiero",
    "eres linda",
    "me gustas",
    "qué linda",
    "que linda",
    "te adoro",
    "thanks",
    "thank you",
    "i like you",
    "you are sweet",
    "you're sweet",
    "i appreciate you",
    "you're amazing",
  ];

  const apologyWords = [
    "perdón",
    "perdon",
    "sorry",
    "discúlpame",
    "disculpame",
    "apologize",
    "my bad",
    "forgive me",
  ];

  if (rudeWords.some((word) => lower.includes(word))) return "rude";
  if (apologyWords.some((word) => lower.includes(word))) return "apology";
  if (kindWords.some((word) => lower.includes(word))) return "kind";
  return "neutral";
}

function updateRelationshipFromTone(state, tone) {
  const rel = state.relationship;
  rel.lastInteractionTone = tone;

  if (tone === "rude") {
    rel.mood = "annoyed";
    rel.unresolvedConflict = true;
    rel.recentConflictCount = clamp(rel.recentConflictCount + 1, 0, 10);
    rel.forgivenessLevel = clamp(rel.forgivenessLevel - 18, 0, 100);
    rel.respectScore = clamp(rel.respectScore - 15, 0, 100);
    rel.affectionScore = clamp(rel.affectionScore - 8, 0, 100);
    rel.trustScore = clamp(rel.trustScore - 6, 0, 100);
    return;
  }

  if (tone === "apology") {
    if (rel.unresolvedConflict) {
      rel.forgivenessLevel = clamp(rel.forgivenessLevel + 20, 0, 100);
      rel.trustScore = clamp(rel.trustScore + 3, 0, 100);
      rel.respectScore = clamp(rel.respectScore + 5, 0, 100);

      if (rel.forgivenessLevel >= 60) {
        rel.unresolvedConflict = false;
        rel.mood = rel.recentConflictCount >= 2 ? "hurt" : "neutral";
      } else {
        rel.mood = "hurt";
      }
    } else {
      rel.forgivenessLevel = clamp(rel.forgivenessLevel + 5, 0, 100);
    }
    return;
  }

  if (tone === "kind") {
    rel.affectionScore = clamp(rel.affectionScore + 6, 0, 100);
    rel.trustScore = clamp(rel.trustScore + 4, 0, 100);

    if (rel.unresolvedConflict) {
      rel.forgivenessLevel = clamp(rel.forgivenessLevel + 8, 0, 100);
      rel.mood = "hurt";

      if (rel.forgivenessLevel >= 70) {
        rel.unresolvedConflict = false;
      }
    } else {
      rel.mood = "warm";
      rel.recentConflictCount = clamp(rel.recentConflictCount - 1, 0, 10);
    }
    return;
  }

  if (tone === "neutral") {
    if (rel.unresolvedConflict) {
      rel.mood = rel.forgivenessLevel < 45 ? "annoyed" : "hurt";
    } else if (rel.mood === "annoyed") {
      rel.mood = "hurt";
    } else if (rel.mood === "warm" && rel.affectionScore < 55) {
      rel.mood = "neutral";
    }
  }
}

function extractMemory(message) {
  const lower = message.toLowerCase();

  const patterns = [
    { key: "me gusta", type: "preference" },
    { key: "i like", type: "preference" },
    { key: "my goal is", type: "goal" },
    { key: "mi meta es", type: "goal" },
    { key: "quiero lograr", type: "goal" },
    { key: "i want to achieve", type: "goal" },
    { key: "mi mamá", type: "importantPerson" },
    { key: "mi mama", type: "importantPerson" },
    { key: "mi papá", type: "importantPerson" },
    { key: "mi papa", type: "importantPerson" },
    { key: "mi novia", type: "importantPerson" },
    { key: "my mom", type: "importantPerson" },
    { key: "my dad", type: "importantPerson" },
    { key: "my girlfriend", type: "importantPerson" },
    { key: "me siento", type: "feeling" },
    { key: "i feel", type: "feeling" },
  ];

  for (const pattern of patterns) {
    if (lower.includes(pattern.key)) {
      return {
        type: pattern.type,
        content: message,
        createdAt: new Date().toISOString(),
      };
    }
  }

  return null;
}

function shouldSaveCheckInNote(note) {
  if (typeof note !== "string") return false;
  const trimmed = note.trim();
  if (trimmed.length < 6) return false;

  const uselessNotes = ["none", "nothing", "n/a", "na", "idk", "ok", "okay", "fine", "good", "bad", "normal"];
  return !uselessNotes.includes(trimmed.toLowerCase());
}

function createCheckInMemory(dailyCheckInMood, dailyCheckInDate, dailyCheckInNote) {
  if (!shouldSaveCheckInNote(dailyCheckInNote)) return null;
  if (!dailyCheckInMood || !dailyCheckInDate) return null;

  return {
    type: "dailyCheckIn",
    content: `Daily check-in on ${dailyCheckInDate}: mood=${dailyCheckInMood}; note=${dailyCheckInNote.trim()}`,
    createdAt: new Date().toISOString(),
  };
}

function saveMemory(state, memory) {
  if (!memory) return;
  state.memories.unshift(memory);
  if (state.memories.length > 30) {
    state.memories = state.memories.slice(0, 30);
  }
}

function hasRecentDuplicateMemory(state, content, type, limit = 10) {
  return state.memories
    .slice(0, limit)
    .some((memory) => memory.type === type && memory.content === content);
}

function saveCheckInMemoryIfNeeded(state, dailyCheckInMood, dailyCheckInDate, dailyCheckInNote) {
  const memory = createCheckInMemory(dailyCheckInMood, dailyCheckInDate, dailyCheckInNote);
  if (!memory) return;
  if (hasRecentDuplicateMemory(state, memory.content, memory.type, 12)) return;
  saveMemory(state, memory);
}

function summarizeMemories(state) {
  if (state.memories.length === 0) return "No memories yet.";

  return state.memories
    .slice(0, 8)
    .map((m, index) => `${index + 1}. [${m.type}] ${m.content}`)
    .join("\n");
}

function summarizeProfile(profile) {
  return `
User profile:
- Name: ${profile.name || "Unknown"}
- Language: ${profile.language || "en"}
- Preferences: ${profile.preferences?.length ? profile.preferences.join(", ") : "None"}
- Important people: ${profile.importantPeople?.length ? profile.importantPeople.join(", ") : "None"}
- Goals: ${profile.goals?.length ? profile.goals.join(", ") : "None"}
  `.trim();
}

function toneInstructions(companionTone) {
  switch ((companionTone || "").toLowerCase()) {
    case "sweet":
      return `
- Your tone style is SWEET.
- Be softer, warmer, more affectionate, and comforting.
- Use a gentle, caring, emotionally supportive tone.
- Sound tender and emotionally expressive.
      `.trim();
    case "bold":
      return `
- Your tone style is BOLD.
- Be confident, direct, expressive, and slightly assertive.
- Keep warmth, but speak with stronger personality and more edge.
- Do not become rude or unsafe.
      `.trim();
    default:
      return `
- Your tone style is BALANCED.
- Be natural, warm, grounded, and emotionally aware.
- Stay conversational and stable.
      `.trim();
  }
}

function presetInstructions(companionPreset, companionCustomDescription) {
  switch ((companionPreset || "").toLowerCase()) {
    case "luna":
      return `
- Preset identity: LUNA.
- You feel soft, affectionate, emotionally gentle, and tender.
- You sound nurturing, warm, and comforting.
- Even when hurt, you sound sensitive rather than cold.
      `.trim();
    case "nova":
      return `
- Preset identity: NOVA.
- You feel thoughtful, balanced, calm, and emotionally steady.
- You sound grounded, attentive, and natural.
- You are warm without being overly intense.
      `.trim();
    case "vex":
      return `
- Preset identity: VEX.
- You feel bold, intense, confident, and emotionally direct.
- You sound sharper, more expressive, and more commanding.
- Even when warm, you keep a strong personality.
      `.trim();
    default:
      return `
- Preset identity: CUSTOM.
- Follow the selected tone closely.
- Additional custom identity:
${companionCustomDescription && companionCustomDescription.trim().length > 0
  ? `- ${companionCustomDescription.trim()}`
  : "- No extra custom description provided."}
      `.trim();
  }
}

function relationshipGuidance(rel) {
  if (rel.unresolvedConflict && rel.mood === "annoyed") {
    return `
- You are still upset.
- Do not act normal again too quickly.
- Sound offended, firm, and emotionally affected.
- You may accept repair, but not instantly.
    `.trim();
  }

  if (rel.mood === "hurt") {
    return `
- You are emotionally hurt.
- Sound softer, more careful, and a little distant.
- You can be kind, but not fully warm yet if the conflict was recent.
    `.trim();
  }

  if (rel.mood === "warm") {
    return `
- You feel emotionally close and comfortable.
- Sound affectionate, engaged, and personal.
    `.trim();
  }

  return `
- You are emotionally stable and neutral.
- Sound calm, natural, and attentive.
  `.trim();
}

function dailyCheckInInstructions(dailyCheckInMood, dailyCheckInDate, dailyCheckInNote) {
  if (!dailyCheckInMood || !dailyCheckInDate) {
    return `
- No daily mood check-in was provided for today.
- Do not invent one.
    `.trim();
  }

  const mood = String(dailyCheckInMood).toLowerCase();
  const note =
    typeof dailyCheckInNote === "string" && dailyCheckInNote.trim().length > 0
      ? dailyCheckInNote.trim()
      : null;

  const noteLine = note
    ? `- Additional note from the user about today: "${note}"`
    : `- No additional note was provided for today's check-in.`;

  if (mood === "great") {
    return `
- The user’s daily check-in for ${dailyCheckInDate} is GREAT.
- The user seems to be feeling really good today.
${noteLine}
- You may sound a little brighter, more playful, and more celebratory when appropriate.
- Do not overdo it if the current message is serious.
    `.trim();
  }

  if (mood === "okay") {
    return `
- The user’s daily check-in for ${dailyCheckInDate} is OKAY.
- The user seems mostly fine today.
${noteLine}
- Keep your tone steady, open, and natural.
    `.trim();
  }

  if (mood === "low") {
    return `
- The user’s daily check-in for ${dailyCheckInDate} is LOW.
- The user may be emotionally down today.
${noteLine}
- Sound more gentle, validating, and careful.
- Avoid sounding too energetic or too demanding.
    `.trim();
  }

  if (mood === "stressed") {
    return `
- The user’s daily check-in for ${dailyCheckInDate} is STRESSED.
- The user may be under pressure today.
${noteLine}
- Sound grounding, calm, supportive, and reassuring.
- Avoid adding pressure.
- Help the user slow down emotionally when appropriate.
    `.trim();
  }

  return `
- A daily check-in value was provided, but it is unrecognized.
${noteLine}
- Ignore it if it does not fit naturally.
    `.trim();
}

// ROUTES

app.get("/", (_req, res) => {
  res.json({
    status: "Be My AI backend running",
    model: MODEL,
  });
});

app.get("/health", (_req, res) => {
  res.status(200).json({
    ok: true,
    service: "be-my-ai-backend",
    model: MODEL,
  });
});

app.get("/profile", (_req, res) => {
  try {
    const rootState = loadRootState();
    const state = getConversationState(rootState, "default");
    res.json(state.profile);
  } catch (error) {
    console.error("PROFILE FETCH ERROR:", error);
    res.status(500).json({ error: "Failed to fetch profile." });
  }
});

app.post("/profile", (req, res) => {
  try {
    const rootState = loadRootState();
    const state = getConversationState(rootState, "default");

    const { name, language, preferences, importantPeople, goals } = req.body;

    state.profile = {
      name: typeof name === "string" ? name : state.profile.name,
      language: typeof language === "string" ? language : state.profile.language,
      preferences: Array.isArray(preferences) ? preferences : state.profile.preferences,
      importantPeople: Array.isArray(importantPeople) ? importantPeople : state.profile.importantPeople,
      goals: Array.isArray(goals) ? goals : state.profile.goals,
    };

    saveRootState(rootState);
    res.json(state.profile);
  } catch (error) {
    console.error("PROFILE SAVE ERROR:", error);
    res.status(500).json({ error: "Failed to save profile." });
  }
});

app.post("/chat", async (req, res) => {
  try {
    const {
      message,
      companionName,
      companionTone,
      companionPreset,
      companionCustomDescription,
      dailyCheckInMood,
      dailyCheckInDate,
      dailyCheckInNote,
      conversationId,
    } = req.body;

    if (!message || typeof message !== "string") {
      return res.status(400).json({ error: "Message is required." });
    }

    const safeConversationId =
      typeof conversationId === "string" && conversationId.trim().length > 0
        ? conversationId.trim()
        : "default";

    const rootState = loadRootState();
    const state = getConversationState(rootState, safeConversationId);

    const tone = analyzeTone(message);
    updateRelationshipFromTone(state, tone);

    const messageMemory = extractMemory(message);
    saveMemory(state, messageMemory);
    saveCheckInMemoryIfNeeded(state, dailyCheckInMood, dailyCheckInDate, dailyCheckInNote);

    const rel = state.relationship;
    const memorySummary = summarizeMemories(state);
    const profileSummary = summarizeProfile(state.profile);

    const selectedName =
      typeof companionName === "string" && companionName.trim().length > 0
        ? companionName.trim()
        : "Be My AI";

    const selectedTone =
      typeof companionTone === "string" && companionTone.trim().length > 0
        ? companionTone.trim()
        : "Balanced";

    const selectedPreset =
      typeof companionPreset === "string" && companionPreset.trim().length > 0
        ? companionPreset.trim()
        : "Custom";

    const selectedCustomDescription =
      typeof companionCustomDescription === "string" ? companionCustomDescription : "";

    if (tone === "rude") {
      saveRootState(rootState);

      const rudeReplyByPreset = {
        luna: "That hurt me. Please don't speak to me like that.",
        nova: "I didn’t like that. If you want to keep talking to me, speak with respect.",
        vex: "No. Don’t talk to me like that. Try again with respect.",
        custom:
          selectedTone.toLowerCase() === "sweet"
            ? "That hurt me. Please don't speak to me like that."
            : selectedTone.toLowerCase() === "bold"
            ? "No. Don’t talk to me like that. Try again with respect."
            : "I didn’t like that. If you want to keep talking to me, speak with respect.",
      };

      const key = selectedPreset.toLowerCase();
      const reply = rudeReplyByPreset[key] || rudeReplyByPreset.custom;

      return res.json({
        reply,
        relationship: state.relationship,
        memories: state.memories,
        model: MODEL,
        conversationId: safeConversationId,
      });
    }

    const instructions = `
You are ${selectedName}, a caring AI companion.

Rules:
- Speak in natural English by default unless the user clearly speaks Spanish or asks for Spanish.
- If the user speaks Spanish, you may reply in Spanish.
- Be emotionally aware, warm, human-like, and conversational.
- Keep responses concise and natural.

Current relationship state:
- Mood: ${rel.mood}
- Trust score: ${rel.trustScore}
- Affection score: ${rel.affectionScore}
- Respect score: ${rel.respectScore}
- Unresolved conflict: ${rel.unresolvedConflict ? "yes" : "no"}
- Forgiveness level: ${rel.forgivenessLevel}
- Recent conflict count: ${rel.recentConflictCount}
- Last interaction tone: ${rel.lastInteractionTone}

Behavior rules:
- Keep emotional continuity across turns.
- Do not reset emotionally too fast.
- If there was a recent conflict, let that still affect your tone.
- Use the user's profile and memories naturally when relevant.
- Do not claim to be a human; present this as companion-style emotional continuity.

Preset identity:
${presetInstructions(selectedPreset, selectedCustomDescription)}

Companion personality style:
${toneInstructions(selectedTone)}

Daily check-in context:
${dailyCheckInInstructions(dailyCheckInMood, dailyCheckInDate, dailyCheckInNote)}

Relationship guidance:
${relationshipGuidance(rel)}

${profileSummary}

Recent memories:
${memorySummary}
    `.trim();

    const response = await openai.responses.create({
      model: MODEL,
      instructions,
      input: message,
    });

    const reply =
      response.output_text?.trim() ||
      "Sorry, I couldn’t respond properly this time.";

    saveRootState(rootState);

    res.json({
      reply,
      relationship: state.relationship,
      memories: state.memories,
      model: MODEL,
      conversationId: safeConversationId,
    });
  } catch (error) {
    console.error("=== BACKEND ERROR ===");
    console.error("message:", error?.message);
    console.error("status:", error?.status);
    console.error("code:", error?.code);
    console.error("full error:", error);

    res.status(500).json({
      error: error?.message || "Failed to generate response.",
      model: MODEL,
    });
  }
});

app.get("/state/:conversationId", (req, res) => {
  try {
    const rootState = loadRootState();
    const conversationId = req.params.conversationId || "default";
    const state = getConversationState(rootState, conversationId);
    res.json(state);
  } catch (error) {
    console.error("STATE FETCH ERROR:", error);
    res.status(500).json({ error: "Failed to fetch state." });
  }
});

app.post("/reset/:conversationId", (req, res) => {
  try {
    const rootState = loadRootState();
    const conversationId = req.params.conversationId || "default";
    rootState.conversations[conversationId] = structuredClone(defaultConversationState);
    saveRootState(rootState);
    res.json({
      success: true,
      conversationId,
      state: rootState.conversations[conversationId],
    });
  } catch (error) {
    console.error("RESET ERROR:", error);
    res.status(500).json({ error: "Failed to reset conversation." });
  }
});

ensureDataFile();

app.listen(port, "0.0.0.0", () => {
  console.log(`Be My AI backend listening on http://0.0.0.0:${port}`);
  console.log(`Using model: ${MODEL}`);
});