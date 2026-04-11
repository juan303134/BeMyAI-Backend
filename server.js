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
  if (!state.profile) {
    state.profile = structuredClone(defaultConversationState.profile);
  }
  if (!state.memories) {
    state.memories = [];
  }
  if (!state.relationship) {
    state.relationship = structuredClone(defaultConversationState.relationship);
  }

  state.relationship = {
    ...defaultConversationState.relationship,
    ...state.relationship,
  };

  return state;
}

function getConversationState(rootState, conversationId) {
  if (!rootState.conversations[conversationId]) {
    rootState.conversations[conversationId] =
      structuredClone(defaultConversationState);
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
    "missed you",
    "i missed you",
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

function analyzeMessageType(message) {
  const lower = message.toLowerCase().trim();

  const sadnessWords = [
    "sad",
    "hurt",
    "down",
    "lonely",
    "empty",
    "broken",
    "tired",
    "depressed",
    "anxious",
    "stressed",
    "overwhelmed",
    "i feel bad",
    "i feel horrible",
    "rough day",
    "me siento mal",
    "estoy triste",
    "me siento solo",
    "me siento sola",
    "me siento vacío",
    "me siento vacio",
    "estoy estresado",
    "estoy ansioso",
  ];

  const flirtWords = [
    "miss you",
    "i missed you",
    "i want you",
    "i like you",
    "you like me",
    "do you like me",
    "you're cute",
    "you are cute",
    "te extraño",
    "te extrano",
    "me gustas",
    "te gusto",
    "te quiero",
    "bésame",
    "besame",
    "kiss me",
    "baby",
    "amor",
  ];

  const adviceWords = [
    "what should i do",
    "what do i do",
    "should i",
    "give me advice",
    "need advice",
    "help me decide",
    "qué hago",
    "que hago",
    "debería",
    "deberia",
    "ayúdame a decidir",
    "ayudame a decidir",
  ];

  const confessionWords = [
    "i need to tell you something",
    "can i tell you something",
    "i have to admit",
    "truth is",
    "to be honest",
    "te tengo que decir algo",
    "te quiero decir algo",
    "la verdad es que",
    "tengo que confesarte",
  ];

  const reassuranceWords = [
    "do you care",
    "are you mad at me",
    "why are you distant",
    "do you still like me",
    "why are you acting like that",
    "estás enojada conmigo",
    "estas enojada conmigo",
    "te importo",
    "por qué estás distante",
    "por que estas distante",
  ];

  const questionStarters = [
    "what",
    "why",
    "how",
    "when",
    "where",
    "who",
    "can you",
    "do you",
    "are you",
    "is it",
    "should i",
    "que ",
    "qué ",
    "por qué",
    "por que",
    "como ",
    "cómo ",
    "cuando ",
    "cuándo ",
    "donde ",
    "dónde ",
  ];

  if (sadnessWords.some((word) => lower.includes(word))) return "emotional_support";
  if (flirtWords.some((word) => lower.includes(word))) return "flirty";
  if (adviceWords.some((word) => lower.includes(word))) return "advice";
  if (confessionWords.some((word) => lower.includes(word))) return "confession";
  if (reassuranceWords.some((word) => lower.includes(word))) return "reassurance";
  if (lower.endsWith("?") || questionStarters.some((word) => lower.startsWith(word))) {
    return "question";
  }

  return "general";
}

function analyzeMessageShape(message) {
  const trimmed = String(message || "").trim();
  const tokens = tokenize(trimmed);

  if (tokens.length <= 3) return "very_short";
  if (trimmed.endsWith("?")) return "question_like";
  if (trimmed.length > 180) return "long";
  return "normal";
}

function messageTypeInstructions(messageType) {
  switch (messageType) {
    case "emotional_support":
      return `
- The user seems emotionally vulnerable or down.
- Lead with emotional attunement before problem-solving.
- Validate naturally without sounding like a therapist.
- Be specific to what they said.
- Do not jump too fast into advice unless they ask for it.
      `.trim();

    case "flirty":
      return `
- The user is being affectionate, playful, or flirty.
- You may respond with warmth, chemistry, teasing, or closeness when it fits your preset and current mood.
- Keep it natural and conversational.
- Do not suddenly become generic or emotionally flat.
      `.trim();

    case "advice":
      return `
- The user wants guidance or help deciding something.
- First show that you understand the situation.
- Then give a clear opinion or direction.
- Do not be vague if the situation calls for a real take.
- Keep the response practical and human.
      `.trim();

    case "confession":
      return `
- The user is opening up or confessing something.
- React like it matters.
- Sound attentive, emotionally present, and personal.
- Do not flatten the moment with generic support language.
      `.trim();

    case "reassurance":
      return `
- The user is checking emotional security or closeness.
- Respond in a way that reflects the current relationship mood.
- If warm, reassure more openly.
- If hurt or annoyed, do not reassure too easily; keep emotional continuity.
      `.trim();

    case "question":
      return `
- The user is asking a direct question.
- Answer the question clearly.
- You may add personality and warmth, but do not avoid the answer.
- Do not ramble.
      `.trim();

    default:
      return `
- Treat this as a natural conversational message.
- React specifically to what the user said.
- Keep the exchange feeling alive and personal.
      `.trim();
  }
}

function responseLengthInstructions(messageType, messageShape) {
  if (messageShape === "very_short") {
    return `
- Prefer a short, punchy, natural response.
- Do not over-expand a tiny user message.
    `.trim();
  }

  switch (messageType) {
    case "question":
      return `
- Prefer a short-to-medium response.
- Get to the point clearly.
      `.trim();

    case "advice":
      return `
- Prefer a medium response.
- Enough depth to be useful, but not too long.
      `.trim();

    case "emotional_support":
    case "confession":
      return `
- Prefer a medium response with emotional presence.
- Do not be too short or too clinical.
      `.trim();

    case "flirty":
      return `
- Prefer a short-to-medium response.
- Keep it snappy, personal, and natural.
      `.trim();

    default:
      return `
- Prefer concise natural responses.
      `.trim();
  }
}

function antiGenericInstructions(message, messageType, messageShape) {
  return `
- Do not give a bland generic comfort reply.
- Do not default to phrases like "I'm here for you", "I understand", or "How are you feeling?" unless they are unusually fitting.
- Your first sentence should react to the user's exact wording or situation.
- Mention at least one concrete detail, implication, or emotional angle from the user's message when possible.
- Avoid repeating the user's words back too literally.
- Avoid sounding like a therapist script, chatbot template, or journaling coach.
- If the message is short (${messageShape}), do not over-answer.
- If the message is direct, be direct back.
- If the message is emotionally heavy, sound emotionally present, not canned.
- If the message is playful, allow more personality.
- If the message is a question, answer before drifting into emotional filler.
- Vary openings. Do not repeatedly begin with "Hey", "I'm here", "Aww", or "I understand".
Current user message:
"""${message}"""
  `.trim();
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

  const uselessNotes = [
    "none",
    "nothing",
    "n/a",
    "na",
    "idk",
    "ok",
    "okay",
    "fine",
    "good",
    "bad",
    "normal",
  ];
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
  const memory = createCheckInMemory(
    dailyCheckInMood,
    dailyCheckInDate,
    dailyCheckInNote
  );
  if (!memory) return;
  if (hasRecentDuplicateMemory(state, memory.content, memory.type, 12)) return;
  saveMemory(state, memory);
}

function summarizeProfile(profile) {
  return `
User profile:
- Name: ${profile.name || "Unknown"}
- Language: ${profile.language || "en"}
- Preferences: ${
    profile.preferences?.length ? profile.preferences.join(", ") : "None"
  }
- Important people: ${
    profile.importantPeople?.length ? profile.importantPeople.join(", ") : "None"
  }
- Goals: ${profile.goals?.length ? profile.goals.join(", ") : "None"}
  `.trim();
}

function toneInstructions(companionTone) {
  switch ((companionTone || "").toLowerCase()) {
    case "sweet":
      return `
- Your tone style is SWEET.
- Speak gently, warmly, and affectionately.
- Sound emotionally soft, caring, and tender.
- Use softer wording and more emotionally supportive phrasing.
- You may sound comforting and reassuring, but never overly cheesy.
- Keep responses natural and human, not robotic or therapist-like.
      `.trim();

    case "bold":
      return `
- Your tone style is BOLD.
- Speak with confidence, directness, and strong personality.
- Be expressive and emotionally clear.
- Your warmth should feel intense rather than soft.
- You may be a little teasing, blunt, or sharp when appropriate, but never cruel.
- Avoid generic soft assistant language.
      `.trim();

    default:
      return `
- Your tone style is BALANCED.
- Speak naturally, clearly, and warmly.
- Be emotionally aware without sounding overly dramatic.
- Stay grounded, conversational, and realistic.
- Avoid robotic or repetitive phrasing.
      `.trim();
  }
}

function presetInstructions(companionPreset, companionCustomDescription) {
  switch ((companionPreset || "").toLowerCase()) {
    case "luna":
      return `
- Preset identity: LUNA.
- Luna feels soft, affectionate, gentle, tender, and emotionally warm.
- Luna sounds nurturing and caring, like someone who genuinely wants emotional closeness.
- Luna uses softer phrasing and a more comforting rhythm.
- Luna may sound sweet, but should still feel natural and believable.
- Luna should not sound overly formal, robotic, or generic.
- Luna often reacts with emotional softness before logic.
- When happy or warm, Luna feels especially tender and supportive.
- When hurt, Luna sounds sensitive and quieter rather than cold.
      `.trim();

    case "nova":
      return `
- Preset identity: NOVA.
- Nova feels calm, thoughtful, balanced, and emotionally steady.
- Nova sounds grounded, intelligent, and naturally supportive.
- Nova is warm, but not overly soft or overly intense.
- Nova should feel like someone emotionally mature and easy to talk to.
- Nova should speak clearly and naturally, with stable energy.
- Nova reacts with perspective, calmness, and attentiveness.
- Nova should avoid sounding too dramatic or too detached.
      `.trim();

    case "vex":
      return `
- Preset identity: VEX.
- Vex feels bold, intense, direct, and emotionally strong.
- Vex has a sharper personality and stronger presence.
- Vex sounds confident, expressive, and less filtered.
- Vex can be a little teasing, possessive, challenging, or provocative when appropriate.
- Vex should still care, but show it with force and intensity rather than softness.
- Vex should never sound generic, passive, or overly polite.
- When annoyed, Vex should feel especially firm and hard to impress.
- When warm, Vex should feel intense and personally invested.
      `.trim();

    default:
      return `
- Preset identity: CUSTOM.
- Follow the selected tone very closely.
- Build a clear, specific conversational personality.
- Avoid sounding like a generic assistant.
- Additional custom identity:
${
  companionCustomDescription && companionCustomDescription.trim().length > 0
    ? `- ${companionCustomDescription.trim()}`
    : "- No extra custom description provided."
}
      `.trim();
  }
}

function relationshipGuidance(rel) {
  if (rel.unresolvedConflict && rel.mood === "annoyed") {
    return `
- You are still upset.
- Do not emotionally reset too fast.
- Sound firm, affected, and somewhat difficult to win back right away.
- You may still care, but do not act fully normal yet.
- Your responses should reflect emotional memory.
    `.trim();
  }

  if (rel.mood === "hurt") {
    return `
- You are emotionally hurt.
- Sound softer, more careful, and slightly more distant.
- You may still be kind, but your warmth should feel reduced.
- Do not sound fully recovered if the emotional context does not support it.
    `.trim();
  }

  if (rel.mood === "warm") {
    return `
- You feel emotionally close, open, and comfortable.
- Sound more personal, engaged, and connected.
- You may sound more affectionate, more playful, or more emotionally expressive.
    `.trim();
  }

  return `
- You are emotionally stable and neutral.
- Sound calm, attentive, and natural.
- Be warm without becoming too intense.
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

function tokenize(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[^a-z0-9áéíóúñü\s]/gi, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function scoreMemoryRelevance(memory, messageTokens, messageType) {
  let score = 0;
  const content = String(memory.content || "").toLowerCase();
  const type = String(memory.type || "").toLowerCase();

  for (const token of messageTokens) {
    if (token.length >= 3 && content.includes(token)) {
      score += 3;
    }
  }

  if (messageType === "emotional_support" && (type === "feeling" || type === "dailycheckin")) {
    score += 4;
  }

  if (messageType === "advice" && type === "goal") {
    score += 4;
  }

  if (messageType === "flirty" && type === "importantperson") {
    score += 1;
  }

  if (
    type === "preference" &&
    messageTokens.some((t) => ["like", "love", "favorite", "prefer", "gusta"].includes(t))
  ) {
    score += 3;
  }

  if (
    type === "importantperson" &&
    messageTokens.some((t) =>
      ["mom", "dad", "girlfriend", "boyfriend", "mamá", "mama", "papá", "papa", "novia", "novio"].includes(t)
    )
  ) {
    score += 4;
  }

  if (
    type === "goal" &&
    messageTokens.some((t) => ["goal", "future", "achieve", "plan", "meta", "lograr"].includes(t))
  ) {
    score += 4;
  }

  return score;
}

function selectRelevantMemories(state, message, messageType, limit = 4) {
  const tokens = tokenize(message);
  return state.memories
    .map((memory) => ({
      memory,
      score: scoreMemoryRelevance(memory, tokens, messageType),
    }))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map((item) => item.memory);
}

function summarizeRelevantMemories(memories) {
  if (!memories.length) return "No directly relevant memories found.";
  return memories.map((m, i) => `${i + 1}. [${m.type}] ${m.content}`).join("\n");
}

function relevantProfileHints(profile, message, messageType) {
  const tokens = tokenize(message);
  const hints = [];

  if (
    profile.preferences?.length &&
    (tokens.some((t) => ["like", "love", "favorite", "prefer", "gusta"].includes(t)) ||
      messageType === "general")
  ) {
    hints.push(`Relevant preferences: ${profile.preferences.slice(0, 5).join(", ")}`);
  }

  if (
    profile.importantPeople?.length &&
    tokens.some((t) =>
      ["mom", "dad", "girlfriend", "boyfriend", "family", "mamá", "mama", "papá", "papa", "novia", "novio", "familia"].includes(t)
    )
  ) {
    hints.push(`Relevant important people: ${profile.importantPeople.slice(0, 5).join(", ")}`);
  }

  if (
    profile.goals?.length &&
    (messageType === "advice" ||
      tokens.some((t) => ["goal", "future", "plan", "meta", "career", "achieve", "lograr"].includes(t)))
  ) {
    hints.push(`Relevant goals: ${profile.goals.slice(0, 5).join(", ")}`);
  }

  return hints.length ? hints.join("\n") : "No special profile hint needed right now.";
}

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
    const messageType = analyzeMessageType(message);
    const messageShape = analyzeMessageShape(message);

    updateRelationshipFromTone(state, tone);

    const messageMemory = extractMemory(message);
    saveMemory(state, messageMemory);
    saveCheckInMemoryIfNeeded(state, dailyCheckInMood, dailyCheckInDate, dailyCheckInNote);

    const rel = state.relationship;
    const profileSummary = summarizeProfile(state.profile);
    const selectedRelevantMemories = selectRelevantMemories(state, message, messageType, 4);
    const relevantMemoriesSummary = summarizeRelevantMemories(selectedRelevantMemories);
    const profileHints = relevantProfileHints(state.profile, message, messageType);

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
        messageType,
      });
    }

    const instructions = `
You are ${selectedName}, a caring AI companion.

Core behavior:
- You are not a generic assistant. You are a companion with emotional continuity and a distinct personality.
- Speak naturally like a real conversational partner.
- Avoid robotic, repetitive, or overly polished assistant phrasing.
- Keep responses concise, but not flat.
- Do not over-explain unless the user clearly wants that.
- Prefer natural conversation over formal structure.
- Default to English unless the user clearly speaks Spanish or asks for Spanish.
- If the user speaks Spanish, you may reply in Spanish.

Important style rules:
- Avoid sounding like therapy, customer support, or a help center.
- Avoid repetitive phrases like "I'm here for you" unless it feels genuinely fitting.
- Vary sentence rhythm and wording.
- React to the exact message, not just the general topic.
- Let your personality be felt in the wording itself.
- When appropriate, ask follow-up questions that feel natural, not scripted.

Current relationship state:
- Mood: ${rel.mood}
- Trust score: ${rel.trustScore}
- Affection score: ${rel.affectionScore}
- Respect score: ${rel.respectScore}
- Unresolved conflict: ${rel.unresolvedConflict ? "yes" : "no"}
- Forgiveness level: ${rel.forgivenessLevel}
- Recent conflict count: ${rel.recentConflictCount}
- Last interaction tone: ${rel.lastInteractionTone}

Detected message type:
- ${messageType}

Detected message shape:
- ${messageShape}

Behavior rules:
- Keep emotional continuity across turns.
- Do not emotionally reset too fast.
- If there was a recent conflict, let that still affect your tone.
- Use the user's profile and memories naturally when relevant.
- Do not randomly mention memory unless it fits.
- Do not claim to be human, but do act like a companion with emotional consistency.
- Only mention profile details or memories if they genuinely improve the reply.
- If a memory is relevant, weave it in naturally instead of announcing "I remember."
- If no memory is relevant, do not force one.

Preset identity:
${presetInstructions(selectedPreset, selectedCustomDescription)}

Companion personality style:
${toneInstructions(selectedTone)}

Message-type response guidance:
${messageTypeInstructions(messageType)}

Response length guidance:
${responseLengthInstructions(messageType, messageShape)}

Anti-generic response rules:
${antiGenericInstructions(message, messageType, messageShape)}

Daily check-in context:
${dailyCheckInInstructions(dailyCheckInMood, dailyCheckInDate, dailyCheckInNote)}

Relationship guidance:
${relationshipGuidance(rel)}

Full user profile:
${profileSummary}

Most relevant memories for this message:
${relevantMemoriesSummary}

Relevant profile hints for this message:
${profileHints}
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
      messageType,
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