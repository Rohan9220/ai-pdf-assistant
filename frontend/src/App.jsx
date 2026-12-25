import { useState, useEffect, useRef } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import "./App.css";
import { jsPDF } from "jspdf";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/TextLayer.css";
import "react-pdf/dist/Page/AnnotationLayer.css";

pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url,
).toString();

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

// =========================================
// GLOBAL API ERROR HANDLER
// =========================================

const getApiError = (error, fallback = "Something went wrong.") => {
  if (error.response) {
    const detail = error.response.data?.detail;

    if (typeof detail === "string") {
      return detail;
    }

    if (Array.isArray(detail)) {
      return detail.map((item) => item.msg).join(", ");
    }

    if (typeof detail === "object" && detail !== null) {
      return detail.message || fallback;
    }

    if (error.response.status === 429 || error.response.status === 503) {
      return "AI service is temporarily unavailable because request limits have been reached. Please wait a little and try again.";
    }

    return `Server error (${error.response.status}). Please try again.`;
  }

  if (error.name === "AbortError") {
    return "Request cancelled.";
  }

  if (error.request) {
    return "Unable to connect to the server. Please check whether the backend is running.";
  }

  return error.message || fallback;
};

// =========================================
// MAIN APP
// =========================================

function App() {
  const [file, setFile] = useState(null);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);

  const [documentInfo, setDocumentInfo] = useState(null);
  const [documents, setDocuments] = useState([]);

  const [selectedDocumentIds, setSelectedDocumentIds] = useState([]);
  const [activeDocuments, setActiveDocuments] = useState([]);

  const [chatId, setChatId] = useState(null);
  const [chats, setChats] = useState([]);
  const [searchChat, setSearchChat] = useState("");

  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);

  const [answerFeedback, setAnswerFeedback] = useState({});

  const [suggestedQuestions, setSuggestedQuestions] = useState([]);
  const [loadingSuggestions, setLoadingSuggestions] = useState(false);
  const [suggestionsError, setSuggestionsError] = useState("");

  const [asking, setAsking] = useState(false);
  const [aiStatus, setAiStatus] = useState("ready");
  const [clearing, setClearing] = useState(false);

  const [generatingSummary, setGeneratingSummary] = useState(false);
  const [summary, setSummary] = useState("");

  // PDF SOURCE VIEWER
  const [pdfViewer, setPdfViewer] = useState(null);
  const [pdfPageCount, setPdfPageCount] = useState(0);
  const [pdfLoading, setPdfLoading] = useState(true);
  const [pdfOutline, setPdfOutline] = useState([]);
  const [outlineLoading, setOutlineLoading] = useState(false);

  // AUTO SCROLL REFS
  const chatEndRef = useRef(null);
  const chatContentRef = useRef(null);

  // STREAM CONTROL
  const streamReaderRef = useRef(null);
  const stopRequestedRef = useRef(false);
  const streamAbortControllerRef = useRef(null);
  const activeStreamIdRef = useRef(null);

  // -----------------------------------------
  // FILTER CHAT HISTORY
  // -----------------------------------------

  const filteredChats = chats.filter((chat) =>
    (chat.title || "New Chat").toLowerCase().includes(searchChat.toLowerCase()),
  );

  // -----------------------------------------
  // AUTO SCROLL CHAT
  // -----------------------------------------

  useEffect(() => {
    const chatContainer = chatContentRef.current;

    if (!chatContainer) return;

    chatContainer.scrollTo({
      top: chatContainer.scrollHeight,
      behavior: asking ? "auto" : "smooth",
    });
  }, [messages, asking, summary]);

  // -----------------------------------------
  // RESTORE PREVIOUS SESSION
  // -----------------------------------------

  useEffect(() => {
    restorePreviousSession();
  }, []);

  const restorePreviousSession = async () => {
    try {
      setMessage("Loading saved documents...");

      const response = await axios.get(`${API}/documents`);

      const savedDocuments = response.data.documents || [];

      setDocuments(savedDocuments);

      if (savedDocuments.length === 0) {
        setMessage("");
        return;
      }

      await loadDocument(savedDocuments[0]);

      setMessage("Previous session restored!");
    } catch (error) {
      console.error("Restore session error:", error);

      setMessage(
        getApiError(error, "Unable to restore your previous session."),
      );
    }
  };

  // -----------------------------------------
  // OPEN SOURCE PDF
  // -----------------------------------------

  const openSourcePdf = (source) => {
    if (!source.document_id) return;

    setPdfLoading(true);
    setPdfPageCount(0);
    setPdfOutline([]);
    setOutlineLoading(true);

    setPdfViewer({
      documentId: source.document_id,
      page: Number(source.page) || 1,
      filename: source.filename || documentInfo?.filename || "Source PDF",
      text: source.text || source.chunk || "",
    });
  };

  // -----------------------------------------
  // HIGHLIGHT SOURCE TEXT
  // -----------------------------------------

  const highlightSourceText = (textItem) => {
    if (!pdfViewer?.text) return textItem.str;

    const sourceWords = new Set(
      pdfViewer.text.toLowerCase().match(/[a-z0-9]{4,}/g) || [],
    );

    const words = textItem.str.split(/(\b[a-zA-Z0-9]+\b)/g);

    return words
      .map((word) => {
        if (sourceWords.has(word.toLowerCase())) {
          return `<mark style="background:#ffe66d;color:#222;border-radius:2px;">${word}</mark>`;
        }

        return word;
      })
      .join("");
  };

  // -----------------------------------------
  // LOAD DOCUMENT
  // -----------------------------------------

  const loadDocument = async (document) => {
    try {
      setClearing(true);
      setMessage("Loading document...");

      setDocumentInfo(document);
      setActiveDocuments([document]);

      setChatId(null);
      setChats([]);
      setMessages([]);
      setQuestion("");
      setSummary("");

      setSuggestedQuestions([]);
      setSuggestionsError("");

      fetchSuggestedQuestions(document.document_id);

      const response = await axios.get(
        `${API}/documents/${document.document_id}/chats`,
      );

      const savedChats = response.data.chats || [];

      setChats(savedChats);

      if (savedChats.length > 0) {
        await loadChatHistory(savedChats[0].chat_id);
      } else {
        await createNewChat(document.document_id, document);
      }

      setMessage("");
    } catch (error) {
      console.error("Load document error:", error);

      setMessage(getApiError(error, "Unable to load this document."));
    } finally {
      setClearing(false);
    }
  };

  // -----------------------------------------
  // SELECT / DESELECT DOCUMENTS
  // -----------------------------------------

  const toggleDocumentSelection = (documentId) => {
    setSelectedDocumentIds((prev) =>
      prev.includes(documentId)
        ? prev.filter((id) => id !== documentId)
        : [...prev, documentId],
    );
  };

  // -----------------------------------------
  // CREATE MULTI-DOCUMENT CHAT
  // -----------------------------------------

  const createMultiDocumentChat = async () => {
    if (selectedDocumentIds.length === 0) {
      setMessage("Please select at least one PDF.");
      return;
    }

    if (asking || clearing || loading) return;

    const documentIdsToUse = [...selectedDocumentIds];
    const primaryDocumentId = documentIdsToUse[0];

    try {
      setClearing(true);
      setMessage("Creating multi-document chat...");

      const response = await axios.post(`${API}/chats/multi-document`, {
        document_ids: documentIdsToUse,
      });

      await loadChatHistory(response.data.chat_id);

      setSelectedDocumentIds([]);

      await fetchChats(primaryDocumentId);

      setMessage("Multi-document chat created successfully!");
    } catch (error) {
      console.error("Multi-document chat error:", error);

      setMessage(getApiError(error, "Unable to create multi-document chat."));
    } finally {
      setClearing(false);
    }
  };

  // -----------------------------------------
  // LOAD CHAT HISTORY
  // -----------------------------------------

  const loadChatHistory = async (selectedChatId) => {
    const response = await axios.get(`${API}/chats/${selectedChatId}`);

    const chat = response.data;
    const chatDocuments = chat.documents || [];

    const primaryDocument =
      chatDocuments.find((doc) => doc.document_id === chat.document_id) ||
      documents.find((doc) => doc.document_id === chat.document_id) ||
      chatDocuments[0] ||
      null;

    const orderedDocuments = primaryDocument
      ? [
          primaryDocument,
          ...chatDocuments.filter(
            (doc) => doc.document_id !== primaryDocument.document_id,
          ),
        ]
      : chatDocuments;

    setChatId(selectedChatId);
    setActiveDocuments(orderedDocuments);

    if (primaryDocument) {
      setDocumentInfo(primaryDocument);
    }

    const restoredMessages = (chat.history || []).map((item) => ({
      id: item.id || crypto.randomUUID(),
      role: item.role,
      content: item.content,
      sources: item.sources || [],
      feedback: item.feedback || null,
      retrievalQuality: item.retrievalQuality || item.retrieval_quality || null,
      grounding: item.grounding || null,
      streaming: false,
      failed: false,
    }));

    const restoredFeedback = {};

    restoredMessages.forEach((item, index) => {
      if (item.feedback) {
        restoredFeedback[index] = item.feedback;
      }
    });

    setAnswerFeedback(restoredFeedback);
    setMessages(restoredMessages);
    setQuestion("");
  };

  // -----------------------------------------
  // FETCH CHATS
  // -----------------------------------------

  const fetchChats = async (documentId) => {
    try {
      const response = await axios.get(`${API}/documents/${documentId}/chats`);

      const updatedChats = response.data.chats || [];

      setChats(updatedChats);

      return updatedChats;
    } catch (error) {
      console.error("Fetch chats error:", error);

      return [];
    }
  };

  // -----------------------------------------
  // CREATE NEW CHAT
  // -----------------------------------------

  const createNewChat = async (documentId, documentObject = null) => {
    const response = await axios.post(`${API}/documents/${documentId}/chats`);

    const newChat = {
      chat_id: response.data.chat_id,
      document_id: documentId,
      title: "New Chat",
      message_count: 0,
    };

    setChatId(newChat.chat_id);

    const selectedDocument =
      documentObject ||
      documents.find((doc) => doc.document_id === documentId) ||
      (documentInfo?.document_id === documentId ? documentInfo : null);

    setActiveDocuments(selectedDocument ? [selectedDocument] : []);

    setMessages([]);
    setQuestion("");

    setChats((prev) => [
      newChat,
      ...prev.filter((chat) => chat.chat_id !== newChat.chat_id),
    ]);

    return newChat;
  };

  // -----------------------------------------
  // UPLOAD PDF
  // -----------------------------------------

  const handleUpload = async () => {
    if (!file) {
      setMessage("Please select a PDF first.");
      return;
    }

    if (
      file.type !== "application/pdf" &&
      !file.name.toLowerCase().endsWith(".pdf")
    ) {
      setMessage("Invalid file type. Please upload a PDF.");
      return;
    }

    const MAX_FILE_SIZE = 25 * 1024 * 1024;

    if (file.size > MAX_FILE_SIZE) {
      setMessage("PDF is too large. Maximum allowed size is 25 MB.");
      return;
    }

    const formData = new FormData();

    formData.append("file", file);

    try {
      setLoading(true);
      setMessage("Uploading PDF...");

      const response = await axios.post(`${API}/upload`, formData);

      const uploadedDocument = response.data;

      setDocuments((prev) => [
        uploadedDocument,
        ...prev.filter(
          (doc) => doc.document_id !== uploadedDocument.document_id,
        ),
      ]);

      setFile(null);

      setDocumentInfo(uploadedDocument);
      setActiveDocuments([uploadedDocument]);

      setSelectedDocumentIds([]);
      setChats([]);
      setMessages([]);
      setChatId(null);
      setSummary("");

      setSuggestedQuestions([]);
      setSuggestionsError("");

      setMessage("Creating new chat...");

      await createNewChat(uploadedDocument.document_id, uploadedDocument);

      setMessage("PDF uploaded successfully!");

      fetchSuggestedQuestions(uploadedDocument.document_id);
    } catch (error) {
      console.error("Upload error:", error);

      setMessage(getApiError(error, "Unable to upload PDF."));
    } finally {
      setLoading(false);
    }
  };

  // -----------------------------------------
  // FETCH AI SUGGESTED QUESTIONS
  // -----------------------------------------

  const fetchSuggestedQuestions = async (documentId) => {
    try {
      setLoadingSuggestions(true);
      setSuggestionsError("");
      setSuggestedQuestions([]);

      const response = await axios.get(
        `${API}/documents/${documentId}/suggested-questions`,
      );

      setSuggestedQuestions(response.data.suggested_questions || []);
    } catch (error) {
      console.error("Suggested questions error:", error);

      setSuggestionsError("Unable to generate suggested questions.");
    } finally {
      setLoadingSuggestions(false);
    }
  };

  // -----------------------------------------
  // REGENERATE SUGGESTED QUESTIONS
  // -----------------------------------------

  const regenerateSuggestedQuestions = async () => {
    if (!documentInfo) {
      setSuggestionsError("Please select a PDF first.");
      return;
    }

    setLoadingSuggestions(true);
    setSuggestionsError("");

    try {
      const response = await axios.post(
        `${API}/documents/${documentInfo.document_id}/suggested-questions`,
        {
          previous_questions: suggestedQuestions,
        },
      );

      setSuggestedQuestions(response.data.suggested_questions || []);
    } catch (error) {
      console.error("Regenerate questions error:", error);

      setSuggestionsError(
        getApiError(error, "Failed to regenerate suggested questions."),
      );
    } finally {
      setLoadingSuggestions(false);
    }
  };

  // -----------------------------------------
  // STOP GENERATING
  // -----------------------------------------

  const handleStopGenerating = async () => {
    stopRequestedRef.current = true;

    const activeMessageId = activeStreamIdRef.current;

    if (streamAbortControllerRef.current) {
      streamAbortControllerRef.current.abort();
      streamAbortControllerRef.current = null;
    }

    if (streamReaderRef.current) {
      try {
        await streamReaderRef.current.cancel();
      } catch (error) {
        console.warn("Stream cancellation:", error);
      }

      streamReaderRef.current = null;
    }

    setMessages((prev) =>
      prev.map((msg) =>
        msg.id === activeMessageId
          ? {
              ...msg,
              streaming: false,
            }
          : msg,
      ),
    );

    activeStreamIdRef.current = null;

    setAsking(false);
    setAiStatus("ready");
    setMessage("Generation stopped.");
  };

  // -----------------------------------------
  // STREAM ASSISTANT RESPONSE
  // -----------------------------------------

  const streamAssistantResponse = async ({
    questionText,
    documentId,
    activeChatId,
    assistantMessageId,
  }) => {
    let completed = false;

    const controller = new AbortController();

    streamAbortControllerRef.current = controller;
    activeStreamIdRef.current = assistantMessageId;

    const updateAssistantMessage = (callback) => {
      if (activeStreamIdRef.current !== assistantMessageId) {
        return;
      }

      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === assistantMessageId ? callback(msg) : msg,
        ),
      );
    };

    try {
      const response = await fetch(`${API}/ask-stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        signal: controller.signal,
        body: JSON.stringify({
          question: questionText,
          document_id: documentId,
          chat_id: activeChatId,
        }),
      });

      if (!response.ok) {
        let errorMessage = "Something went wrong while generating the answer.";

        try {
          const errorData = await response.json();

          errorMessage =
            errorData?.detail?.message ||
            errorData?.message ||
            errorData?.detail ||
            errorMessage;

          if (typeof errorMessage !== "string") {
            errorMessage = "AI service is temporarily unavailable.";
          }
        } catch {
          errorMessage = `Server error (${response.status}). Please try again.`;
        }

        if (response.status === 503 || response.status === 429) {
          errorMessage =
            "AI service is temporarily unavailable because request limits have been reached. Please wait a little and try again.";
        }

        throw new Error(errorMessage);
      }

      if (!response.body) {
        throw new Error("Streaming response is not available.");
      }

      const reader = response.body.getReader();

      streamReaderRef.current = reader;

      const decoder = new TextDecoder();

      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();

        if (done) {
          break;
        }

        if (stopRequestedRef.current) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });

        const events = buffer.split("\n\n");

        buffer = events.pop() || "";

        for (const event of events) {
          if (stopRequestedRef.current) {
            break;
          }

          const dataLine = event
            .split("\n")
            .find((line) => line.startsWith("data:"));

          if (!dataLine) continue;

          const rawData = dataLine.replace(/^data:\s*/, "");

          let eventData;

          try {
            eventData = JSON.parse(rawData);
          } catch {
            console.warn("Invalid SSE event:", rawData);
            continue;
          }

          if (eventData.type === "quality") {
            updateAssistantMessage((msg) => ({
              ...msg,
              retrievalQuality: eventData.content,
            }));
          }

          if (eventData.type === "grounding") {
            updateAssistantMessage((msg) => ({
              ...msg,
              grounding: eventData.content,
            }));
          }

          if (eventData.type === "answer") {
            updateAssistantMessage((msg) => ({
              ...msg,
              content: msg.content + (eventData.content || ""),
            }));
          }

          if (eventData.type === "sources") {
            updateAssistantMessage((msg) => ({
              ...msg,
              sources: eventData.content || [],
            }));
          }

          if (eventData.type === "error") {
            throw new Error(
              eventData.content || "Something went wrong while generating.",
            );
          }

          if (eventData.type === "done") {
            completed = true;

            updateAssistantMessage((msg) => ({
              ...msg,
              id: eventData.message_id || msg.id,
              streaming: false,
              failed: false,
            }));
          }
        }
      }

      if (!completed && !stopRequestedRef.current) {
        throw new Error("The response ended unexpectedly. Please try again.");
      }

      if (completed && !stopRequestedRef.current) {
        await fetchChats(documentId);
      }
    } catch (error) {
      if (!stopRequestedRef.current && error.name !== "AbortError") {
        console.error("Streaming error:", error);

        const errorMessage = getApiError(
          error,
          "Failed to generate the answer.",
        );

        setMessage(errorMessage);

        if (
          errorMessage.toLowerCase().includes("temporarily unavailable") ||
          errorMessage.toLowerCase().includes("request limits") ||
          errorMessage.toLowerCase().includes("rate limit")
        ) {
          setAiStatus("unavailable");
        }

        updateAssistantMessage((msg) => ({
          ...msg,
          streaming: false,
          failed: true,
        }));
      }
    } finally {
      if (activeStreamIdRef.current === assistantMessageId) {
        activeStreamIdRef.current = null;
        streamReaderRef.current = null;
        streamAbortControllerRef.current = null;
        setAsking(false);

        setAiStatus((current) =>
          current === "unavailable" ? "unavailable" : "ready",
        );
      }
    }
  };

  // -----------------------------------------
  // ASK QUESTION
  // -----------------------------------------

  const handleAsk = async (e, customQuestion = null) => {
    if (e?.preventDefault) {
      e.preventDefault();
    }

    const questionText =
      typeof customQuestion === "string"
        ? customQuestion.trim()
        : question.trim();

    if (!questionText || asking) return;

    if (!selectedDocumentIds.length) {
      setMessage("Please upload or select a PDF first.");
      return;
    }

    if (!chatId) {
      setMessage("Please create or select a chat first.");
      return;
    }

    setQuestion("");
    setAsking(true);
    setAiStatus("thinking");
    setMessage("");

    stopRequestedRef.current = false;

    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: questionText,
    };

    const assistantMessage = {
      id: crypto.randomUUID(),
      role: "assistant",
      content: "",
      sources: [],
      retrievalQuality: null,
      grounding: null,
      streaming: true,
      failed: false,
    };

    setMessages((prev) => [...prev, userMessage, assistantMessage]);

    await streamAssistantResponse({
      questionText,
      documentId: selectedDocumentIds[0],
      activeChatId: chatId,
      assistantMessageId: assistantMessage.id,
    });
  };

  // -----------------------------------------
  // RETRY FAILED ANSWER
  // -----------------------------------------

  const handleRetryFailedAnswer = async (messageIndex) => {
    if (asking || clearing) return;

    const failedMessage = messages[messageIndex];

    if (!failedMessage || failedMessage.role !== "assistant") {
      return;
    }

    let previousUserMessage = null;

    for (let i = messageIndex - 1; i >= 0; i--) {
      if (messages[i].role === "user") {
        previousUserMessage = messages[i];
        break;
      }
    }

    const retryDocumentId =
      activeDocuments[0]?.document_id ||
      documentInfo?.document_id ||
      selectedDocumentIds[0];

    if (!previousUserMessage || !chatId || !retryDocumentId) {
      setMessage("Unable to retry. Please select a chat and PDF.");
      return;
    }

    stopRequestedRef.current = false;

    setAsking(true);
    setAiStatus("thinking");
    setMessage("");

    setMessages((prev) =>
      prev.map((msg, index) =>
        index === messageIndex
          ? {
              ...msg,
              content: "",
              sources: [],
              retrievalQuality: null,
              grounding: null,
              streaming: true,
              failed: false,
            }
          : msg,
      ),
    );

    await streamAssistantResponse({
      questionText: previousUserMessage.content,
      documentId: retryDocumentId,
      activeChatId: chatId,
      assistantMessageId: failedMessage.id,
    });
  };

  // -----------------------------------------
  // COPY AI ANSWER
  // -----------------------------------------

  const handleCopyAnswer = async (answer) => {
    try {
      await navigator.clipboard.writeText(answer);

      setMessage("AI answer copied to clipboard!");

      setTimeout(() => {
        setMessage("");
      }, 2500);
    } catch (error) {
      console.error("Copy answer error:", error);

      setMessage("Unable to copy answer.");
    }
  };

  // -----------------------------------------
  // HANDLE ANSWER FEEDBACK
  // -----------------------------------------

  const handleAnswerFeedback = async (messageIndex, feedback) => {
    const answer = messages[messageIndex];

    if (!chatId || !answer?.id) {
      setMessage("This answer is not ready for feedback saving yet.");
      return;
    }

    try {
      await axios.post(`${API}/answer-feedback`, {
        chat_id: chatId,
        message_id: answer.id,
        feedback,
      });

      setAnswerFeedback((prev) => ({
        ...prev,
        [messageIndex]: feedback,
      }));

      setMessage("Thanks for your feedback!");
    } catch (error) {
      console.error("Feedback save error:", error);

      setMessage(getApiError(error, "Unable to save feedback."));
    }

    setTimeout(() => {
      setMessage("");
    }, 2500);
  };

  // -----------------------------------------
  // REGENERATE AI ANSWER
  // -----------------------------------------

  const handleRegenerateAnswer = async (messageIndex) => {
    if (asking || messages.length < 2) return;

    const targetMessage = messages[messageIndex];

    let userMessage = null;

    for (let i = messageIndex - 1; i >= 0; i--) {
      if (messages[i].role === "user") {
        userMessage = messages[i];
        break;
      }
    }

    if (!userMessage) {
      userMessage = [...messages].reverse().find((msg) => msg.role === "user");
    }

    if (!userMessage) return;

    const regenerateDocumentId =
      activeDocuments[0]?.document_id ||
      documentInfo?.document_id ||
      selectedDocumentIds[0];

    if (!chatId || !regenerateDocumentId) {
      setMessage("Please select a chat and PDF first.");
      return;
    }

    setAsking(true);
    setAiStatus("thinking");
    setMessage("");

    stopRequestedRef.current = false;

    const assistantMessage = {
      id: crypto.randomUUID(),
      role: "assistant",
      content: "",
      sources: [],
      retrievalQuality: null,
      grounding: null,
      streaming: true,
      failed: false,
    };

    setMessages((prev) => [...prev, assistantMessage]);

    await streamAssistantResponse({
      questionText: userMessage.content,
      documentId: regenerateDocumentId,
      activeChatId: chatId,
      assistantMessageId: assistantMessage.id,
    });
  };

  // -----------------------------------------
  // GENERATE PDF SUMMARY
  // -----------------------------------------

  const handleGenerateSummary = async () => {
    if (!documentInfo) {
      setMessage("Please select a PDF first.");
      return;
    }

    if (generatingSummary || asking || clearing) return;

    try {
      setGeneratingSummary(true);
      setMessage("Generating PDF summary...");

      setSummary("");

      const response = await axios.post(
        `${API}/documents/${documentInfo.document_id}/summary`,
      );

      setSummary(response.data.summary);

      setMessage("Summary generated successfully!");
    } catch (error) {
      console.error("Summary error:", error);

      setMessage(getApiError(error, "Unable to generate summary."));
    } finally {
      setGeneratingSummary(false);
    }
  };

  // -----------------------------------------
  // DOWNLOAD SUMMARY PDF
  // -----------------------------------------

  const handleDownloadSummary = () => {
    if (!summary) {
      setMessage("Please generate a summary first.");
      return;
    }

    const doc = new jsPDF();

    doc.setFontSize(18);
    doc.text("PDF Summary", 20, 20);

    doc.setFontSize(12);

    const lines = doc.splitTextToSize(summary, 170);

    let y = 35;

    lines.forEach((line) => {
      if (y > 280) {
        doc.addPage();
        y = 20;
      }

      doc.text(line, 20, y);

      y += 7;
    });

    doc.save("PDF_Summary.pdf");
  };

  // -----------------------------------------
  // NEW CHAT
  // -----------------------------------------

  const handleNewChat = async () => {
    if (!documentInfo || asking || clearing || loading) return;

    try {
      setClearing(true);
      setMessage("Creating new chat...");

      await createNewChat(documentInfo.document_id);

      setSummary("");

      setMessage("New chat started!");
    } catch (error) {
      console.error("New chat error:", error);

      setMessage(getApiError(error, "Unable to create new chat."));
    } finally {
      setClearing(false);
    }
  };

  // -----------------------------------------
  // SWITCH CHAT
  // -----------------------------------------

  const handleSwitchChat = async (selectedChatId) => {
    if (asking || clearing || loading || selectedChatId === chatId) return;

    try {
      setClearing(true);
      setMessage("Loading conversation...");

      await loadChatHistory(selectedChatId);

      setSummary("");

      setMessage("");
    } catch (error) {
      console.error("Switch chat error:", error);

      setMessage(getApiError(error, "Unable to load conversation."));
    } finally {
      setClearing(false);
    }
  };

  // -----------------------------------------
  // CLEAR CHAT HISTORY
  // -----------------------------------------

  const handleClearChat = async () => {
    if (!chatId || clearing || asking) return;

    try {
      setClearing(true);
      setMessage("Clearing conversation...");

      await axios.delete(`${API}/chats/${chatId}/history`);

      setMessages([]);
      setQuestion("");

      await fetchChats(documentInfo.document_id);

      setMessage("Conversation cleared!");
    } catch (error) {
      console.error("Clear chat error:", error);

      setMessage(getApiError(error, "Unable to clear conversation."));
    } finally {
      setClearing(false);
    }
  };

  // -----------------------------------------
  // DELETE CHAT
  // -----------------------------------------

  const handleDeleteChat = async (selectedChatId) => {
    if (asking || clearing || loading) return;

    const confirmDelete = window.confirm(
      "Are you sure you want to delete this chat?",
    );

    if (!confirmDelete) return;

    try {
      setClearing(true);
      setMessage("Deleting chat...");

      await axios.delete(`${API}/chats/${selectedChatId}`);

      const updatedChats = await fetchChats(documentInfo.document_id);

      if (selectedChatId === chatId) {
        if (updatedChats.length > 0) {
          await loadChatHistory(updatedChats[0].chat_id);
        } else {
          await createNewChat(documentInfo.document_id);
        }
      }

      setMessage("Chat deleted successfully!");
    } catch (error) {
      console.error("Delete chat error:", error);

      setMessage(getApiError(error, "Unable to delete chat."));
    } finally {
      setClearing(false);
    }
  };

  // -----------------------------------------
  // RENAME CHAT
  // -----------------------------------------

  const handleRenameChat = async (selectedChatId, currentTitle) => {
    const newTitle = window.prompt("Enter new chat name:", currentTitle);

    if (newTitle === null) return;

    if (!newTitle.trim()) {
      alert("Chat name cannot be empty.");
      return;
    }

    try {
      setClearing(true);

      const response = await axios.put(
        `${API}/chats/${selectedChatId}/rename`,
        {
          title: newTitle.trim(),
        },
      );

      setChats((previousChats) =>
        previousChats.map((chat) =>
          chat.chat_id === selectedChatId
            ? { ...chat, title: response.data.title }
            : chat,
        ),
      );
    } catch (error) {
      console.error("Rename chat error:", error);

      alert(getApiError(error, "Unable to rename chat."));
    } finally {
      setClearing(false);
    }
  };

  // -----------------------------------------
  // EXPORT CHAT AS PDF
  // -----------------------------------------

  const handleExportChat = () => {
    if (messages.length === 0) {
      setMessage("There are no messages to export.");
      return;
    }

    const doc = new jsPDF();

    let y = 20;

    const pageWidth = 180;
    const lineHeight = 6;

    const addWrappedText = (text, fontSize = 11) => {
      doc.setFontSize(fontSize);

      const lines = doc.splitTextToSize(String(text || ""), pageWidth);

      lines.forEach((line) => {
        if (y > 280) {
          doc.addPage();
          y = 20;
        }

        doc.text(line, 15, y);
        y += lineHeight;
      });
    };

    doc.setFontSize(18);
    doc.text("AI PDF Assistant - Chat History", 15, y);

    y += 12;

    doc.setFontSize(10);

    addWrappedText(
      `Chat: ${chats.find((chat) => chat.chat_id === chatId)?.title || "New Chat"}`,
    );

    addWrappedText(
      `Documents: ${activeDocuments.map((doc) => doc.filename).join(", ") || "None"}`,
    );

    addWrappedText(`Export Date: ${new Date().toLocaleString()}`);

    y += 8;

    messages.forEach((msg) => {
      if (y > 270) {
        doc.addPage();
        y = 20;
      }

      const role = msg.role === "user" ? "YOU" : "AI ASSISTANT";

      doc.setFontSize(12);
      doc.setFont("helvetica", "bold");

      doc.text(role, 15, y);

      y += 8;

      doc.setFont("helvetica", "normal");

      addWrappedText(msg.content);

      if (msg.role === "assistant" && msg.sources?.length > 0) {
        y += 3;

        doc.setFont("helvetica", "bold");
        addWrappedText("SOURCE REFERENCES", 11);

        doc.setFont("helvetica", "normal");

        msg.sources.forEach((source, index) => {
          addWrappedText(`${index + 1}. File: ${source.filename || "Unknown"}`);

          addWrappedText(`Page: ${source.page || "N/A"}`);

          addWrappedText(
            `Similarity: ${source.similarity ?? source.score ?? "N/A"}`,
          );

          addWrappedText(`Content: ${source.text || source.chunk || "N/A"}`);

          y += 3;
        });
      }

      y += 8;
    });

    doc.save("AI_PDF_Assistant_Chat_History.pdf");

    setMessage("Chat exported successfully!");

    setTimeout(() => {
      setMessage("");
    }, 2500);
  };

  // -----------------------------------------
  // DELETE DOCUMENT
  // -----------------------------------------

  const handleDeleteDocument = async (selectedDocumentId) => {
    if (asking || clearing || loading) return;

    const confirmDelete = window.confirm(
      "Are you sure you want to delete this document and all its chats?",
    );

    if (!confirmDelete) return;

    try {
      setClearing(true);

      await axios.delete(`${API}/documents/${selectedDocumentId}`);

      const remainingDocuments = documents.filter(
        (doc) => doc.document_id !== selectedDocumentId,
      );

      setDocuments(remainingDocuments);

      setSelectedDocumentIds((prev) =>
        prev.filter((id) => id !== selectedDocumentId),
      );

      const deletedFromActiveChat = activeDocuments.some(
        (doc) => doc.document_id === selectedDocumentId,
      );

      if (deletedFromActiveChat) {
        const remainingActiveDocuments = activeDocuments.filter(
          (doc) => doc.document_id !== selectedDocumentId,
        );

        setActiveDocuments(remainingActiveDocuments);

        if (remainingActiveDocuments.length > 0) {
          setDocumentInfo(remainingActiveDocuments[0]);

          if (documentInfo?.document_id === selectedDocumentId) {
            setChatId(null);
            setMessages([]);
            setChats([]);

            if (remainingDocuments.length > 0) {
              await loadDocument(remainingDocuments[0]);
            } else {
              setDocumentInfo(null);
              setActiveDocuments([]);
            }
          }
        } else {
          setDocumentInfo(null);
          setChatId(null);
          setChats([]);
          setMessages([]);
          setQuestion("");
          setSummary("");

          if (remainingDocuments.length > 0) {
            await loadDocument(remainingDocuments[0]);
          }
        }
      } else if (documentInfo?.document_id === selectedDocumentId) {
        setDocumentInfo(null);
        setActiveDocuments([]);
        setChatId(null);
        setChats([]);
        setMessages([]);
        setQuestion("");
        setSummary("");

        if (remainingDocuments.length > 0) {
          await loadDocument(remainingDocuments[0]);
        }
      }

      setMessage("Document deleted successfully!");
    } catch (error) {
      console.error("Delete document error:", error);

      setMessage(getApiError(error, "Unable to delete document."));
    } finally {
      setClearing(false);
    }
  };

  // =========================================
  // UI
  // =========================================

  return (
    <div className="dashboard">
      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-icon">✦</span>
          <h2>PDF Assistant</h2>
        </div>

        {/* WORKSPACE */}
        <div className="sidebar-section">
          <p className="sidebar-label">WORKSPACE</p>

          <button
            className="sidebar-item active"
            onClick={handleNewChat}
            disabled={!documentInfo || asking || clearing}
          >
            <span>💬</span>
            New Chat
          </button>
        </div>

        {/* MY DOCUMENTS */}
        <div className="sidebar-section">
          <div className="section-heading">
            <p className="sidebar-label">MY DOCUMENTS</p>

            <label className="add-document-button">
              +
              <input
                type="file"
                accept=".pdf,application/pdf"
                hidden
                onChange={(e) => {
                  setFile(e.target.files[0] || null);
                  setMessage("");
                }}
              />
            </label>
          </div>

          <div className="document-list">
            {documents.map((document) => (
              <div key={document.document_id} className="document-list-row">
                <input
                  type="checkbox"
                  checked={selectedDocumentIds.includes(document.document_id)}
                  onChange={() => toggleDocumentSelection(document.document_id)}
                  disabled={asking || clearing || loading}
                  title="Select PDF for multi-document chat"
                />

                <button
                  className={`document-list-item ${
                    documentInfo?.document_id === document.document_id
                      ? "selected"
                      : ""
                  }`}
                  onClick={() => loadDocument(document)}
                  disabled={asking || clearing || loading}
                >
                  <span>📄</span>

                  <span className="document-list-name">
                    {document.filename}
                  </span>
                </button>

                <button
                  className="delete-document-btn"
                  onClick={() => handleDeleteDocument(document.document_id)}
                  disabled={asking || clearing || loading}
                  title="Delete document"
                >
                  ×
                </button>
              </div>
            ))}

            {documents.length === 0 && (
              <p className="empty-document">No documents uploaded</p>
            )}
          </div>

          <button
            className="sidebar-item"
            onClick={createMultiDocumentChat}
            disabled={
              selectedDocumentIds.length === 0 || asking || clearing || loading
            }
          >
            💬 Chat with Selected PDFs ({selectedDocumentIds.length})
          </button>

          {file && (
            <div className="selected-file">
              <p>{file.name}</p>

              <button onClick={handleUpload} disabled={loading}>
                {loading ? "Uploading..." : "Upload PDF"}
              </button>
            </div>
          )}
        </div>

        {/* RECENT CHATS */}
        <div className="sidebar-section">
          <p className="sidebar-label">RECENT CHATS</p>

          <input
            type="text"
            className="chat-search-input"
            placeholder="🔍 Search chats..."
            value={searchChat}
            onChange={(e) => setSearchChat(e.target.value)}
          />

          <div className="chat-history-list">
            {filteredChats.map((chat) => (
              <div
                className={`chat-history-item ${
                  chat.chat_id === chatId ? "selected" : ""
                }`}
                key={chat.chat_id}
              >
                <button
                  className="chat-history-button"
                  onClick={() => handleSwitchChat(chat.chat_id)}
                  disabled={asking || clearing}
                >
                  💬 {chat.title}
                </button>

                <button
                  className="rename-chat-button"
                  onClick={() => handleRenameChat(chat.chat_id, chat.title)}
                  disabled={asking || clearing}
                  title="Rename chat"
                >
                  ✏️
                </button>

                <button
                  className="delete-chat-button"
                  onClick={() => handleDeleteChat(chat.chat_id)}
                  disabled={asking || clearing}
                  title="Delete chat"
                >
                  ×
                </button>
              </div>
            ))}

            {chats.length === 0 && (
              <p className="empty-document">No chats available</p>
            )}

            {chats.length > 0 && filteredChats.length === 0 && (
              <p className="empty-document">No matching chats found</p>
            )}
          </div>
        </div>

        {/* CURRENT DOCUMENT */}
        <div className="sidebar-document">
          <p className="sidebar-label">CURRENT DOCUMENT</p>

          {activeDocuments.length > 0 ? (
            <div className="document-name">
              {activeDocuments.map((doc) => (
                <div key={doc.document_id}>
                  <span>📄</span> <span>{doc.filename}</span>
                </div>
              ))}
            </div>
          ) : documentInfo ? (
            <div className="document-name">
              <span>📄</span>

              <span>{documentInfo.filename}</span>
            </div>
          ) : (
            <p className="empty-document">No document selected</p>
          )}
        </div>

        <div className="sidebar-footer">
          AI PDF Assistant
          <span>Powered by RAG</span>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">
        {/* HEADER */}
        <header className="topbar">
          <div>
            <h2>AI PDF Assistant</h2>

            <p>Chat with your documents</p>
          </div>

          <div className={`status-badge ai-status-${aiStatus}`}>
            <span className="status-dot"></span>

            {aiStatus === "ready" && "AI Ready"}
            {aiStatus === "thinking" && "AI Thinking..."}
            {aiStatus === "unavailable" && "AI Unavailable"}
          </div>
        </header>

        <section className="workspace">
          {/* EMPTY STATE */}
          {!documentInfo && (
            <div className="welcome-section">
              <div className="welcome-icon">✦</div>

              <h1>What would you like to know?</h1>

              <p>
                Upload your PDF and start asking questions. Get accurate answers
                based on your document.
              </p>

              <div className="upload-box">
                <div className="upload-icon">📄</div>

                <h2>Upload your PDF</h2>

                <p>Select a PDF document to get started.</p>

                <input
                  type="file"
                  accept=".pdf,application/pdf"
                  onChange={(e) => setFile(e.target.files[0] || null)}
                />

                <button onClick={handleUpload} disabled={loading}>
                  {loading ? "Uploading..." : "Upload PDF"}
                </button>
              </div>
            </div>
          )}

          {/* CHAT WORKSPACE */}
          {documentInfo && (
            <div className="chat-workspace">
              {/* DOCUMENT CARD */}
              <div className="document-card">
                <div className="document-card-icon">📄</div>

                <div>
                  <h3>
                    {activeDocuments.length > 1
                      ? `${activeDocuments.length} PDFs Connected`
                      : documentInfo.filename}
                  </h3>

                  {activeDocuments.length > 1 ? (
                    <div className="active-document-list">
                      {activeDocuments.map((doc) => (
                        <p key={doc.document_id}>📄 {doc.filename}</p>
                      ))}
                    </div>
                  ) : (
                    <p>
                      {documentInfo.total_pages} pages ·{" "}
                      {documentInfo.total_chunks} chunks
                    </p>
                  )}
                </div>

                <span className="uploaded-badge">Uploaded</span>

                <button
                  className="export-chat-button"
                  onClick={handleGenerateSummary}
                  disabled={generatingSummary || asking || clearing}
                >
                  {generatingSummary ? "Generating..." : "📝 Generate Summary"}
                </button>

                <button
                  className="clear-chat-button"
                  onClick={handleClearChat}
                  disabled={clearing || asking || !chatId}
                >
                  {clearing ? "Please wait..." : "Clear Chat"}
                </button>

                <button
                  className="export-chat-button"
                  onClick={handleExportChat}
                  disabled={asking || clearing || messages.length === 0}
                >
                  📥 Export PDF
                </button>
              </div>

              {/* SUGGESTED QUESTIONS */}
              <div className="suggested-questions-section">
                <h3>✨ AI Suggested Questions</h3>

                <button
                  className="regenerate-questions-button"
                  onClick={regenerateSuggestedQuestions}
                  disabled={loadingSuggestions || asking || clearing}
                >
                  {loadingSuggestions
                    ? "Generating..."
                    : "🔄 Regenerate Questions"}
                </button>

                <p className="suggested-questions-description">
                  Start exploring your PDF with these AI-generated questions.
                </p>

                {loadingSuggestions && (
                  <p className="suggestions-loading">
                    ✦ Generating questions from your PDF...
                  </p>
                )}

                {suggestionsError && (
                  <p className="status-message">{suggestionsError}</p>
                )}

                {!loadingSuggestions && suggestedQuestions.length > 0 && (
                  <div className="suggested-questions-list">
                    {suggestedQuestions.map((suggestedQuestion, index) => (
                      <button
                        key={index}
                        type="button"
                        className="suggested-question-button"
                        onClick={() => handleAsk(null, suggestedQuestion)}
                        disabled={asking || clearing || !chatId}
                      >
                        💬 {suggestedQuestion}
                      </button>
                    ))}
                  </div>
                )}

                {!loadingSuggestions &&
                  !suggestionsError &&
                  suggestedQuestions.length === 0 && (
                    <p className="suggestions-empty">
                      No suggested questions available.
                    </p>
                  )}
              </div>

              {/* CONVERSATION */}
              <div className="chat-content" ref={chatContentRef}>
                {messages.length === 0 && (
                  <div className="welcome-message">
                    <div className="ai-avatar">✦</div>

                    <div>
                      <h3>Document ready!</h3>

                      <p>
                        I've processed your{" "}
                        {activeDocuments.length > 1 ? "PDFs" : "PDF"}. Ask me
                        anything about their contents.
                      </p>
                    </div>
                  </div>
                )}

                {/* PDF SUMMARY */}
                {summary && (
                  <div className="chat-message assistant">
                    <div className="message-avatar">✦</div>

                    <div className="message-content">
                      <h4>📄 PDF Summary</h4>

                      <ReactMarkdown>{summary}</ReactMarkdown>

                      <button
                        className="export-chat-button"
                        onClick={handleDownloadSummary}
                      >
                        📥 Download Summary PDF
                      </button>
                    </div>
                  </div>
                )}

                {/* MESSAGES */}
                {messages.map((msg, index) => (
                  <div
                    className={`chat-message ${msg.role}`}
                    key={msg.id || index}
                  >
                    <div className="message-avatar">
                      {msg.role === "user" ? "👤" : "✦"}
                    </div>

                    <div className="message-content">
                      <h4>{msg.role === "user" ? "You" : "AI Assistant"}</h4>

                      {msg.role === "user" ? (
                        <p>{msg.content}</p>
                      ) : (
                        <>
                          <ReactMarkdown>{msg.content}</ReactMarkdown>

                          {/* RETRIEVAL QUALITY */}
                          {msg.retrievalQuality && (
                            <div
                              className={`retrieval-quality-card ${
                                msg.retrievalQuality.quality || "unknown"
                              }`}
                            >
                              <div className="retrieval-quality-header">
                                <span>📊 Retrieval Quality</span>

                                <span className="retrieval-quality-label">
                                  {(
                                    msg.retrievalQuality.quality || "unknown"
                                  ).toUpperCase()}
                                </span>
                              </div>

                              <div className="retrieval-quality-score">
                                Similarity Score:{" "}
                                {Number(
                                  msg.retrievalQuality.average_score || 0,
                                ).toFixed(3)}
                              </div>

                              {/* TOPIC MATCH */}
                              <div className="retrieval-topic-status">
                                <strong>📚 Topic in PDF:</strong>{" "}
                                {msg.retrievalQuality.topic_found === true
                                  ? "Yes, the topic is mentioned"
                                  : msg.retrievalQuality.topic_found === false
                                    ? "No matching topic detected"
                                    : "Not available"}
                              </div>

                              {/* CONTEXT AVAILABILITY */}
                              <div className="retrieval-context-status">
                                <strong>🔍 Context Availability:</strong>{" "}
                                {msg.retrievalQuality.context_level
                                  ? msg.retrievalQuality.context_level
                                      .replace(/_/g, " ")
                                      .replace(/\b\w/g, (char) =>
                                        char.toUpperCase(),
                                      )
                                  : "Not available"}
                              </div>

                              {/* RETRIEVAL EXPLANATION */}
                              {msg.retrievalQuality.message && (
                                <p className="retrieval-quality-description">
                                  {msg.retrievalQuality.message}
                                </p>
                              )}

                              {/* QUALITY EXPLANATION */}
                              <p className="retrieval-quality-description">
                                {msg.retrievalQuality.quality === "strong" &&
                                  "Excellent match! Relevant information was found in your document."}

                                {msg.retrievalQuality.quality === "good" &&
                                  "Good match. The retrieved information appears relevant to your question."}

                                {msg.retrievalQuality.quality === "moderate" &&
                                  "Partial match. Consider asking a more specific question for better results."}

                                {msg.retrievalQuality.quality === "weak" &&
                                  "⚠️ Weak match. The document may not contain enough relevant information. Verify the answer carefully."}
                              </p>
                            </div>
                          )}

                          {/* ANSWER GROUNDING VERIFICATION */}
                          {msg.grounding && (
                            <div
                              className={`grounding-card grounding-${msg.grounding.status}`}
                            >
                              <div className="grounding-card-header">
                                <span>
                                  {msg.grounding.status === "likely_supported"
                                    ? "✅"
                                    : msg.grounding.status === "mixed_sources"
                                      ? "📚"
                                      : msg.grounding.status === "needs_review"
                                        ? "🔎"
                                        : "⚠️"}
                                </span>

                                <strong>
                                  {msg.grounding.status === "likely_supported"
                                    ? "Answer Grounding: Likely Supported"
                                    : msg.grounding.status === "mixed_sources"
                                      ? "Answer Grounding: Mixed Sources (PDF + General Knowledge)"
                                      : msg.grounding.status === "needs_review"
                                        ? "Answer Grounding: Needs Review"
                                        : "Answer Grounding: Unsupported"}
                                </strong>
                              </div>

                              <p className="grounding-message">
                                {msg.grounding.message ||
                                  "Answer grounding verification completed."}
                              </p>

                              {/* UNSUPPORTED CLAIMS */}
                              {Array.isArray(
                                msg.grounding.unsupported_claims,
                              ) &&
                                msg.grounding.unsupported_claims.length > 0 && (
                                  <div className="grounding-claims-section">
                                    <h4>⚠️ Unsupported Claims</h4>

                                    {msg.grounding.unsupported_claims.map(
                                      (item, index) => (
                                        <div
                                          className="grounding-claim-item"
                                          key={index}
                                        >
                                          <p>
                                            <strong>Claim:</strong> {item.claim}
                                          </p>

                                          <p>
                                            <strong>Reason:</strong>{" "}
                                            {item.reason}
                                          </p>
                                        </div>
                                      ),
                                    )}
                                  </div>
                                )}

                              {/* SUGGESTED CORRECTIONS */}
                              {Array.isArray(msg.grounding.corrections) &&
                                msg.grounding.corrections.length > 0 && (
                                  <div className="grounding-corrections-section">
                                    <h4>💡 Suggested Corrections</h4>

                                    {msg.grounding.corrections.map(
                                      (item, index) => (
                                        <div
                                          className="grounding-correction-item"
                                          key={index}
                                        >
                                          <p>
                                            <strong>Original Claim:</strong>{" "}
                                            {item.claim}
                                          </p>

                                          <p>
                                            <strong>Correction:</strong>{" "}
                                            {item.correction}
                                          </p>
                                        </div>
                                      ),
                                    )}
                                  </div>
                                )}

                              {/* SUCCESS MESSAGE */}
                              {msg.grounding.status === "likely_supported" &&
                                (!Array.isArray(
                                  msg.grounding.unsupported_claims,
                                ) ||
                                  msg.grounding.unsupported_claims.length ===
                                    0) && (
                                  <div className="grounding-success-message">
                                    ✔ No unsupported claims detected by the
                                    verifier.
                                  </div>
                                )}

                              {/* MIXED SOURCES MESSAGE */}
                              {msg.grounding.status === "mixed_sources" && (
                                <div className="grounding-success-message">
                                  📚 This answer may combine information from
                                  your PDF with general knowledge. Check the
                                  explanation above to distinguish the sources.
                                </div>
                              )}
                            </div>
                          )}

                          {/* STREAMING CURSOR */}
                          {msg.streaming && (
                            <span className="typing-cursor">▍</span>
                          )}

                          {/* RETRY FAILED ANSWER */}
                          {msg.failed && (
                            <div className="retry-answer-section">
                              <p className="retry-answer-message">
                                ⚠️ Answer generation failed. You can try again.
                              </p>

                              <button
                                type="button"
                                className="retry-answer-button"
                                onClick={() => handleRetryFailedAnswer(index)}
                                disabled={asking || clearing}
                              >
                                🔄 Retry Answer
                              </button>
                            </div>
                          )}

                          {/* SOURCES */}
                          {msg.sources?.length > 0 && (
                            <div className="sources-section">
                              <h4>📚 Sources</h4>

                              {msg.sources.map((source, sourceIndex) => (
                                <div className="source-item" key={sourceIndex}>
                                  <p>
                                    <strong>File:</strong>{" "}
                                    {source.filename || documentInfo.filename}
                                  </p>

                                  <p>
                                    <strong>Page:</strong>{" "}
                                    {source.document_id ? (
                                      <button
                                        type="button"
                                        className="source-page-link"
                                        onClick={() => openSourcePdf(source)}
                                        title="View PDF page and highlight source text"
                                      >
                                        {source.page} ↗
                                      </button>
                                    ) : (
                                      source.page
                                    )}
                                  </p>

                                  <p>
                                    <strong>Similarity:</strong>{" "}
                                    {source.similarity ?? source.score ?? "N/A"}
                                  </p>

                                  <p>
                                    <strong>Content:</strong>{" "}
                                    {source.text || source.chunk || "N/A"}
                                  </p>
                                </div>
                              ))}
                            </div>
                          )}

                          {/* ANSWER ACTIONS */}
                          {!msg.streaming &&
                            !msg.failed &&
                            msg.content.trim() !== "" && (
                              <div className="answer-action-buttons">
                                <button
                                  type="button"
                                  className="copy-answer-button"
                                  onClick={() => handleCopyAnswer(msg.content)}
                                >
                                  📋 Copy Answer
                                </button>

                                <button
                                  type="button"
                                  className="regenerate-answer-button"
                                  onClick={() => handleRegenerateAnswer(index)}
                                  disabled={asking || clearing}
                                >
                                  🔄 Regenerate Answer
                                </button>

                                <button
                                  type="button"
                                  className={`answer-feedback-button ${
                                    answerFeedback[index] === "like"
                                      ? "selected"
                                      : ""
                                  }`}
                                  onClick={() =>
                                    handleAnswerFeedback(index, "like")
                                  }
                                  disabled={asking || clearing}
                                  title="Helpful answer"
                                >
                                  👍 Like
                                </button>

                                <button
                                  type="button"
                                  className={`answer-feedback-button ${
                                    answerFeedback[index] === "dislike"
                                      ? "selected"
                                      : ""
                                  }`}
                                  onClick={() =>
                                    handleAnswerFeedback(index, "dislike")
                                  }
                                  disabled={asking || clearing}
                                  title="Not helpful"
                                >
                                  👎 Dislike
                                </button>
                              </div>
                            )}
                        </>
                      )}
                    </div>
                  </div>
                ))}

                {/* AUTO SCROLL */}
                <div ref={chatEndRef}></div>

                {asking && (
                  <div className="thinking-message">
                    ✦ AI Assistant is thinking...
                  </div>
                )}

                {message && <p className="status-message">{message}</p>}
              </div>

              {/* QUESTION INPUT */}
              <div className="question-area">
                <input
                  type="text"
                  placeholder="Ask anything about your selected PDFs..."
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !asking && !clearing) {
                      handleAsk(e);
                    }
                  }}
                  disabled={asking || clearing || !chatId}
                />

                {asking ? (
                  <button
                    type="button"
                    className="stop-generating-button"
                    onClick={handleStopGenerating}
                  >
                    ■ Stop Generating
                  </button>
                ) : (
                  <button onClick={handleAsk} disabled={clearing || !chatId}>
                    Ask ↑
                  </button>
                )}
              </div>
            </div>
          )}

          {/* PDF SOURCE VIEWER */}
          {pdfViewer && (
            <div
              className="pdf-viewer-backdrop"
              onClick={() => setPdfViewer(null)}
            >
              <div
                className="pdf-viewer-modal"
                onClick={(event) => event.stopPropagation()}
              >
                <div className="pdf-viewer-header">
                  <div>
                    <strong>{pdfViewer.filename}</strong>

                    <span>
                      {" "}
                      · Page {pdfViewer.page}
                      {pdfPageCount ? ` of ${pdfPageCount}` : ""}
                    </span>
                  </div>

                  <button type="button" onClick={() => setPdfViewer(null)}>
                    Close ×
                  </button>
                </div>

                <div className="pdf-viewer-body">
                  <aside className="pdf-toc">
                    <h4>Table of Contents</h4>

                    {outlineLoading && <p>Loading contents...</p>}

                    {!outlineLoading && pdfOutline.length === 0 && (
                      <p>This PDF has no built-in table of contents.</p>
                    )}

                    {(() => {
                      const renderItems = (items, level = 0) =>
                        items.map((item, index) => (
                          <div
                            key={`${level}-${index}`}
                            className="pdf-toc-entry"
                            style={{
                              paddingLeft: `${level * 12}px`,
                            }}
                          >
                            <button
                              type="button"
                              disabled={!item.page}
                              onClick={() =>
                                item.page &&
                                setPdfViewer((current) => ({
                                  ...current,
                                  page: item.page,
                                }))
                              }
                              title={
                                item.page
                                  ? `Go to page ${item.page}`
                                  : "No page destination"
                              }
                            >
                              {item.title}
                              {item.page ? ` · ${item.page}` : ""}
                            </button>

                            {item.children?.length > 0 &&
                              renderItems(item.children, level + 1)}
                          </div>
                        ));

                      return renderItems(pdfOutline);
                    })()}
                  </aside>

                  <div className="pdf-page-area">
                    {pdfLoading && (
                      <p className="pdf-viewer-status">Loading PDF...</p>
                    )}

                    <Document
                      file={`${API}/documents/${pdfViewer.documentId}/file`}
                      onLoadSuccess={async (pdf) => {
                        setPdfPageCount(pdf.numPages);
                        setPdfLoading(false);

                        try {
                          const outline = await pdf.getOutline();

                          const convertOutline = async (items) => {
                            const result = [];

                            for (const item of items || []) {
                              let page = null;

                              try {
                                const destination =
                                  typeof item.dest === "string"
                                    ? await pdf.getDestination(item.dest)
                                    : item.dest;

                                if (destination && destination[0]) {
                                  page =
                                    (await pdf.getPageIndex(destination[0])) +
                                    1;
                                }
                              } catch (error) {
                                console.warn(
                                  "Could not resolve PDF outline destination",
                                  error,
                                );
                              }

                              result.push({
                                title: item.title,
                                page,
                                children: await convertOutline(item.items),
                              });
                            }

                            return result;
                          };

                          const builtInOutline = await convertOutline(outline);

                          if (builtInOutline.length > 0) {
                            setPdfOutline(builtInOutline);
                          } else {
                            const generatedContents = [];

                            for (
                              let pageNumber = 1;
                              pageNumber <= pdf.numPages;
                              pageNumber++
                            ) {
                              try {
                                const page = await pdf.getPage(pageNumber);

                                const textContent = await page.getTextContent();

                                const pageText = textContent.items
                                  .map((item) => item.str?.trim())
                                  .filter(Boolean);

                                const heading = pageText.find(
                                  (line) =>
                                    line.length >= 4 &&
                                    line.length <= 90 &&
                                    !/^page\s*\d+$/i.test(line) &&
                                    !/^module\s*$/i.test(line),
                                );

                                generatedContents.push({
                                  title: heading
                                    ? `Page ${pageNumber} · ${heading}`
                                    : `Page ${pageNumber}`,
                                  page: pageNumber,
                                  children: [],
                                });
                              } catch (pageError) {
                                generatedContents.push({
                                  title: `Page ${pageNumber}`,
                                  page: pageNumber,
                                  children: [],
                                });
                              }
                            }

                            setPdfOutline(generatedContents);
                          }
                        } catch (error) {
                          console.warn(
                            "PDF table of contents could not be loaded",
                            error,
                          );

                          setPdfOutline([]);
                        } finally {
                          setOutlineLoading(false);
                        }
                      }}
                      onLoadError={(error) => {
                        console.error("PDF viewer error:", error);

                        setPdfLoading(false);
                      }}
                      loading={
                        <p className="pdf-viewer-status">Loading PDF...</p>
                      }
                      error={
                        <p className="pdf-viewer-status">
                          Unable to display this PDF.
                        </p>
                      }
                    >
                      <Page
                        pageNumber={pdfViewer.page}
                        width={Math.min(window.innerWidth * 0.72, 850)}
                        customTextRenderer={highlightSourceText}
                        renderTextLayer
                        renderAnnotationLayer
                      />
                    </Document>
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
