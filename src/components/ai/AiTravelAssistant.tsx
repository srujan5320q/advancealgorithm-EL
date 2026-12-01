import React, { useState, useRef, useEffect } from 'react';
import {
  Sparkles,
  Send,
  Compass,
  Car,
  Clock,
  DollarSign,
  PlusCircle,
  RotateCcw,
  Bot,
  User,
  Zap,
} from 'lucide-react';
import {
  Resort,
  Attraction,
  Itinerary,
  ChatMessage,
  RouteMatrix,
} from '../../types';
import {
  queryTravelAssistant,
  AssistantContext,
} from '../../services/aiAssistantService';

interface AiTravelAssistantProps {
  destinationName: string;
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  nearbyAttractions: Attraction[];
  radiusKm: number;
  tripAttractions: Attraction[];
  itinerary: Itinerary | null;
  matrix: RouteMatrix | null;
  onAddAttractionsToTrip: (attractions: Attraction[]) => void;
  onTriggerOptimization: () => void;
}

export const AiTravelAssistant: React.FC<AiTravelAssistantProps> = ({
  destinationName,
  resort,
  nearbyAttractions,
  radiusKm,
  tripAttractions,
  itinerary,
  matrix,
  onAddAttractionsToTrip,
  onTriggerOptimization,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      sender: 'assistant',
      text: `Hello! I am your **TOUR EXPLORE AI Assistant** for **${destinationName}**.\n\nI am connected to verified geographical coordinates and the OSRM road routing engine around **${resort.name}** (${nearbyAttractions.length} attractions within ${radiusKm} km).\n\nHow can I assist your journey planning today?`,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    },
  ]);

  const [inputQuery, setInputQuery] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const quickPrompts = [
    'Which attractions are closest to my resort?',
    'Generate a 1-day sightseeing plan',
    'What are the opening hours of temples?',
    'Estimate my total trip expenses',
    'Optimize visiting sequence to reduce travel distance',
  ];

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSendMessage = async (textToSend: string) => {
    if (!textToSend.trim() || isProcessing) return;

    const userMessage: ChatMessage = {
      id: `user_${Date.now()}`,
      sender: 'user',
      text: textToSend,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInputQuery('');
    setIsProcessing(true);

    const context: AssistantContext = {
      destinationName,
      resort,
      nearbyAttractions,
      radiusKm,
      currentTripAttractions: tripAttractions,
      itinerary,
      matrix: matrix?.matrix || {},
    };

    try {
      const response = await queryTravelAssistant(textToSend, context);
      setMessages((prev) => [...prev, response]);
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        {
          id: `err_${Date.now()}`,
          sender: 'assistant',
          text: 'I encountered an error retrieving geographical data. Please try asking again.',
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      ]);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleExecuteAction = (action: ChatMessage['suggested_action']) => {
    if (!action) return;
    if (action.type === 'add_attraction' && Array.isArray(action.payload)) {
      onAddAttractionsToTrip(action.payload);
      alert(`Added ${action.payload.length} attractions to My Trip!`);
    } else if (action.type === 'optimize_trip') {
      onTriggerOptimization();
    }
  };

  const handleResetChat = () => {
    setMessages([
      {
        id: 'welcome_reset',
        sender: 'assistant',
        text: `Conversation refreshed. How can I help you explore around **${resort.name}**?`,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
    ]);
  };

  return (
    <div className="bg-white rounded-2xl border border-stone-200 shadow-xs max-w-4xl mx-auto flex flex-col h-[700px] overflow-hidden">
      {/* Header */}
      <div className="p-4 border-b border-stone-200 bg-gradient-to-r from-purple-50 via-stone-50 to-brand-50 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-purple-600 to-brand-600 text-white flex items-center justify-center shadow-xs">
            <Sparkles className="w-5 h-5 text-amber-200" />
          </div>
          <div>
            <h3 className="font-serif font-bold text-stone-900 text-sm">
              TOUR EXPLORE AI Assistant
            </h3>
            <p className="text-[11px] text-stone-500">
              Grounded in live GIS database for <strong>{resort.name}</strong>
            </p>
          </div>
        </div>

        <button
          onClick={handleResetChat}
          className="text-stone-400 hover:text-stone-700 p-1.5 rounded-lg hover:bg-stone-100 transition"
          title="Clear chat"
        >
          <RotateCcw className="w-4 h-4" />
        </button>
      </div>

      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.map((msg) => {
          const isUser = msg.sender === 'user';
          return (
            <div
              key={msg.id}
              className={`flex items-start gap-3 ${
                isUser ? 'flex-row-reverse' : ''
              }`}
            >
              {/* Avatar */}
              <div
                className={`w-7 h-7 rounded-lg flex items-center justify-center text-xs shrink-0 ${
                  isUser
                    ? 'bg-stone-900 text-white'
                    : 'bg-gradient-to-tr from-purple-600 to-brand-600 text-white shadow-xs'
                }`}
              >
                {isUser ? <User className="w-4 h-4" /> : <Bot className="w-4 h-4" />}
              </div>

              {/* Message Bubble */}
              <div
                className={`max-w-[80%] rounded-2xl p-4 text-xs leading-relaxed ${
                  isUser
                    ? 'bg-stone-900 text-white rounded-tr-xs'
                    : 'bg-stone-50 border border-stone-200 text-stone-800 rounded-tl-xs shadow-2xs'
                }`}
              >
                {/* Text with simple markdown formatting */}
                <div className="whitespace-pre-wrap space-y-1">
                  {msg.text.split('\n').map((line, idx) => {
                    // Bold headers
                    if (line.startsWith('**') && line.endsWith('**')) {
                      return (
                        <div key={idx} className="font-bold text-stone-900 mt-1">
                          {line.replace(/\*\*/g, '')}
                        </div>
                      );
                    }
                    return <div key={idx}>{line}</div>;
                  })}
                </div>

                {/* Suggested Action Pill */}
                {msg.suggested_action && (
                  <div className="mt-3 pt-2.5 border-t border-stone-200">
                    <button
                      onClick={() => handleExecuteAction(msg.suggested_action)}
                      className="px-3.5 py-1.5 bg-gradient-to-r from-purple-600 to-brand-600 hover:from-purple-700 hover:to-brand-700 text-white font-bold text-[11px] rounded-xl shadow-xs transition flex items-center gap-1.5 cursor-pointer"
                    >
                      <Zap className="w-3.5 h-3.5 text-amber-300" />
                      {msg.suggested_action.label}
                    </button>
                  </div>
                )}

                <div
                  className={`text-[9px] mt-1.5 text-right ${
                    isUser ? 'text-stone-400' : 'text-stone-400'
                  }`}
                >
                  {msg.timestamp}
                </div>
              </div>
            </div>
          );
        })}

        {isProcessing && (
          <div className="flex items-center gap-2 text-stone-400 text-xs italic pl-10">
            <Sparkles className="w-3.5 h-3.5 animate-spin" />
            Analyzing road matrix and verified coordinates...
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Suggested Quick Prompt Chips */}
      <div className="px-4 py-2 border-t border-stone-100 bg-stone-50/70 overflow-x-auto no-scrollbar flex items-center gap-1.5 text-[11px]">
        {quickPrompts.map((prompt, idx) => (
          <button
            key={idx}
            onClick={() => handleSendMessage(prompt)}
            className="px-2.5 py-1 rounded-lg bg-white border border-stone-200 hover:border-purple-300 hover:text-purple-700 text-stone-600 whitespace-nowrap shrink-0 transition"
          >
            {prompt}
          </button>
        ))}
      </div>

      {/* Input Bar */}
      <div className="p-3 border-t border-stone-200 bg-white flex items-center gap-2">
        <input
          type="text"
          placeholder={`Ask about distances from ${resort.name}, opening hours, budgets, or plans...`}
          value={inputQuery}
          onChange={(e) => setInputQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') handleSendMessage(inputQuery);
          }}
          className="flex-1 px-4 py-2 text-xs border border-stone-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-purple-500"
        />

        <button
          onClick={() => handleSendMessage(inputQuery)}
          disabled={!inputQuery.trim() || isProcessing}
          className="p-2.5 bg-purple-600 hover:bg-purple-700 text-white rounded-xl disabled:opacity-40 transition shadow-xs cursor-pointer"
        >
          <Send className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
};
