import { useEffect, useRef, useState } from "react";
import { BookOpen, Bot, FileText, LoaderCircle, Menu, MessageSquare, Plus, Send, Sparkles, Trash2, UploadCloud, X } from "lucide-react";
const API = import.meta.env.VITE_API_URL || "http://localhost:8000";
function cleanAnswer(value = "") {
  return String(value)
    .replace(/\[Source\s+\d+(?:\s*:[^\]]*)?\]/gi, "")
    .replace(/^\s*Sources?:[^\n]*(?:\n|$)/gim, "")
    .replace(/[ \t]{2,}/g, " ")
    .replace(/\s+([,.;!?])/g, "$1")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export default function App() {
  const [documents,setDocuments]=useState([]),[conversations,setConversations]=useState([]),[activeConversationId,setActiveConversationId]=useState(null);
  const [question,setQuestion]=useState(""),[messages,setMessages]=useState([]),[busy,setBusy]=useState(false),[uploading,setUploading]=useState(false),[deletingDocumentId,setDeletingDocumentId]=useState(null),[deletingConversationId,setDeletingConversationId]=useState(null),[error,setError]=useState(""),[notice,setNotice]=useState("");
  const fileRef=useRef(null),conversationRef=useRef(null);
  const [mobileMenuOpen,setMobileMenuOpen]=useState(false);
  useEffect(()=>{if(conversationRef.current)conversationRef.current.scrollTop=conversationRef.current.scrollHeight},[messages,busy]);
  async function refresh(){try{const r=await fetch(`${API}/documents`);if(r.ok)setDocuments(await r.json())}catch{}}
  async function refreshConversations(){try{const r=await fetch(`${API}/conversations`);if(r.ok)setConversations(await r.json())}catch{}}
  async function loadConversation(id){
    try{const r=await fetch(`${API}/conversations/${id}`);const d=await r.json();if(!r.ok)throw Error(d.detail||"Could not load conversation");setActiveConversationId(id);setMessages((d.messages||[]).map(m=>m.role==="assistant"?{...m,text:cleanAnswer(m.text)}:m));setMobileMenuOpen(false);setError("");setNotice("")}
    catch(e){setError(e.message)}
  }
  async function deleteConversation(conversation){
    if(!window.confirm(`Delete "${conversation.title}" and its messages? This cannot be undone.`))return;
    setDeletingConversationId(conversation.id);setError("");setNotice("");
    try{
      const r=await fetch(`${API}/conversations/${conversation.id}`,{method:"DELETE"});
      const d=await r.json();if(!r.ok)throw Error(d.detail||"Could not delete conversation");
      if(activeConversationId===conversation.id){setActiveConversationId(null);setMessages([]);setQuestion("");}
      await refreshConversations();setNotice("Conversation deleted.");
    }catch(e){setError(e.message)}finally{setDeletingConversationId(null)}
  }
  async function newConversation(){
    try{const r=await fetch(`${API}/conversations`,{method:"POST"});const d=await r.json();if(!r.ok)throw Error(d.detail||"Could not create conversation");setActiveConversationId(d.id);setMessages([]);setQuestion("");setMobileMenuOpen(false);setError("");setNotice("");await refreshConversations()}
    catch(e){setError(e.message)}
  }
  useEffect(()=>{refresh();(async()=>{try{const r=await fetch(`${API}/conversations`);if(!r.ok)return;const items=await r.json();setConversations(items);if(items.length)await loadConversation(items[0].id)}catch{}})()},[]);
  async function deleteDocument(document){
    if(!window.confirm(`Delete "${document.filename}" and its indexed chunks? This cannot be undone.`))return;
    setDeletingDocumentId(document.id);setError("");
    try{
      const r=await fetch(`${API}/documents/${document.id}`,{method:"DELETE"});
      const d=await r.json();if(!r.ok)throw Error(d.detail||"Could not delete document");
      await refresh();
    }catch(e){setError(e.message)}finally{setDeletingDocumentId(null)}
  }
  async function upload(file){
    if(!file)return;setUploading(true);setError("");setNotice("");const body=new FormData();body.append("file",file);
    try{const r=await fetch(`${API}/documents`,{method:"POST",body});const d=await r.json();if(!r.ok)throw Error(d.detail||"Upload failed");setNotice(`Indexed ${d.filename}: ${d.chunks_created} chunks are ready for questions.`);await refresh()}
    catch(e){setError(e.message)}finally{setUploading(false);if(fileRef.current)fileRef.current.value=""}
  }
  async function ask(e){
    e?.preventDefault();const q=question.trim();if(!q||busy||uploading)return;
    setMessages(old=>[...old,{role:"user",text:q}]);setQuestion("");setBusy(true);setError("");setNotice("");
    try{
      let conversationId=activeConversationId;
      if(!conversationId){const created=await fetch(`${API}/conversations`,{method:"POST"});const payload=await created.json();if(!created.ok)throw Error(payload.detail||"Could not create conversation");conversationId=payload.id;setActiveConversationId(conversationId)}
      const r=await fetch(`${API}/query`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:q,top_k:5,conversation_id:conversationId})});
      const d=await r.json();if(!r.ok)throw Error(d.detail||"Query failed");
      setMessages(old=>[...old,{role:"assistant",text:cleanAnswer(d.answer)}]);setActiveConversationId(d.conversation_id||conversationId);await refreshConversations();
    }catch(e){
      setMessages(old=>{
        let failedIndex=-1;
        for(let index=old.length-1;index>=0;index--){
          if(old[index].role==="user"&&old[index].text===q){failedIndex=index;break}
        }
        return failedIndex>=0?old.filter((_,index)=>index!==failedIndex):old;
      });
      setQuestion(q);setError(e.message);
    }finally{setBusy(false)}
  }
  return <div className="shell"><aside className={`sidebar ${mobileMenuOpen?"mobile-open":""}`}><div className="brand"><span className="brand-icon"><Sparkles size={18}/></span>atlas<span className="dot">.</span></div><button className="new" onClick={newConversation} disabled={busy}><Plus size={16}/> New conversation</button><div className="section-label">WORKSPACE</div><div className="nav active"><MessageSquare size={16}/> Knowledge assistant</div><div className="section-label history-label">RECENT CHATS <span>{conversations.length}</span></div><div className="conversation-list">{conversations.map(c=><div className={`conversation-row ${activeConversationId===c.id?"selected":""}`} key={c.id}><button className={`conversation-link ${activeConversationId===c.id?"selected":""}`} onClick={()=>loadConversation(c.id)} title={c.title} disabled={busy||deletingConversationId===c.id}><MessageSquare size={13}/><span>{c.title}</span></button><button className="delete-conversation" onClick={()=>deleteConversation(c)} disabled={busy||deletingConversationId===c.id} title={`Delete ${c.title}`} aria-label={`Delete ${c.title}`}>{deletingConversationId===c.id?<LoaderCircle className="spin" size={13}/>:<Trash2 size={13}/>}</button></div>)}{!conversations.length&&<p className="muted small">Your conversations will appear here.</p>}</div><div className="section-label docs-label">YOUR KNOWLEDGE <span>{documents.length}</span></div><div className="docs">{documents.map(d=><div className="doc-row" key={d.id}><div className="doc"><FileText size={15}/><div><span title={d.filename}>{d.filename}</span><small>{d.chunks} chunks</small></div></div><button className="delete-doc" onClick={()=>deleteDocument(d)} disabled={deletingDocumentId===d.id||busy} title={`Delete ${d.filename}`} aria-label={`Delete ${d.filename}`}>{deletingDocumentId===d.id?<LoaderCircle className="spin" size={14}/>:<Trash2 size={14}/>}</button></div>)}{!documents.length&&<p className="muted small">Uploaded documents will appear here.</p>}</div><div className="side-foot"><i/> Local-first workspace</div></aside>
  {mobileMenuOpen&&<button className="sidebar-backdrop" aria-label="Close navigation" onClick={()=>setMobileMenuOpen(false)}/>}
  <main><header><div className="header-left"><button className="mobile-menu" onClick={()=>setMobileMenuOpen(open=>!open)} aria-label={mobileMenuOpen?"Close navigation":"Open navigation"}>{mobileMenuOpen?<X size={18}/>:<Menu size={18}/>}</button><div><small>WORKSPACE</small><strong>Knowledge assistant</strong></div></div><div className="header-actions"><button className="header-upload" onClick={()=>fileRef.current?.click()} disabled={uploading||busy}>{uploading?<LoaderCircle className="spin" size={14}/>:<UploadCloud size={14}/>} Upload document</button><span className="private"><i/> Local workspace</span></div></header><section className="content"><div className="hero"><div className="hero-icon"><BookOpen size={21}/></div><small>YOUR DOCUMENTS, UNDERSTOOD</small><h1>Ask better questions.<br/><em>Find answers in your knowledge.</em></h1><p>Upload PDFs and text files. Get grounded answers from your uploaded documents.</p></div>
  {!documents.length&&!messages.length&&<div className="welcome"><div className="upload-icon"><UploadCloud size={22}/></div><h3>Start with your knowledge base</h3><p>Upload a PDF or TXT file to make it searchable. Use public or sample documents for this demo.</p><button className="primary" onClick={()=>fileRef.current?.click()} disabled={uploading}>{uploading?<LoaderCircle className="spin" size={16}/>:<Plus size={16}/>} Upload a document</button><small>PDF or TXT · Up to 10 MB</small></div>}
  {!!messages.length&&<div className="conversation" ref={conversationRef}>{messages.map((m,i)=><div className={`message ${m.role}`} key={i}><div className="avatar">{m.role==="assistant"?<Bot size={17}/>:"U"}</div><div className="message-body"><small>{m.role==="assistant"?"ATLAS":"YOU"}</small><p>{m.text}</p></div></div>)}{busy&&<div className="thinking"><LoaderCircle className="spin" size={16}/> Searching your knowledge…</div>}</div>}
  {error&&<div className="error" role="alert">{error}</div>}{notice&&<div className="notice" role="status">{notice}</div>}<form className="composer" onSubmit={ask}><textarea rows="2" value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();ask()}}} placeholder="Ask a question about your documents…"/><div><button type="button" className="attach" onClick={()=>fileRef.current?.click()} disabled={uploading||busy} title="Attach a PDF or TXT document" aria-label="Attach a document"><Plus size={18}/></button><span>Enter to send · Shift + Enter for new line</span><button className="send" disabled={!question.trim()||busy||uploading}><Send size={16}/></button></div></form><footer><Sparkles size={13}/> Conversations are saved locally in PostgreSQL. Answers are grounded in retrieved document context.</footer></section></main><input ref={fileRef} hidden type="file" accept=".pdf,.txt" onChange={e=>upload(e.target.files?.[0])}/></div>
}
