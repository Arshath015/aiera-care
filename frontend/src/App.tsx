import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { BrowserRouter, NavLink, Navigate, Route, Routes, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import {
  Activity, ArrowLeft, Bell, Building2, CalendarClock, ClipboardList,
  LayoutDashboard, LogOut, Menu, MessageSquare, PanelLeftClose, PanelLeftOpen, Search, Send,
  Moon, Settings, ShieldCheck, Stethoscope, Sun, TicketCheck, Users, Phone,
  ArrowUpRight, Plus, Trash2, PhoneIncoming
} from 'lucide-react'
import PatientPortal from './PatientPortal'
import PatientChatPortal from './PatientChatPortal'
import PatientCallbackConsole from './PatientCallbackConsole'
import CallbackPanel, { CallbackBadge } from './CallbackPanel'
import { api, API, SESSION_EXPIRED_EVENT } from './api'
import { ChatTranscript, ResponseDelivery, TicketStatusSelect } from './EscalationParts'
import { matchesPhoneFilter, phoneCallNeedsAttention } from './escalationLogic.ts'
import type { PhoneFilter } from './escalationLogic.ts'
import type { TranscriptMessage } from './EscalationParts'
import './App.css'
import './Escalations.css'

type TokenState = { token: string; user: any } | null

function Login({ onLogin }: { onLogin: (value: TokenState) => void }) {
  const [username, setUsername] = useState('doctor')
  const [password, setPassword] = useState('demo')
  const [error, setError] = useState('')
  const navigate = useNavigate()
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    try {
      const res = await fetch(`${API}/auth/login`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ username, password }) })
      if (!res.ok) throw new Error('Invalid credentials')
      const data = await res.json()
      onLogin(data)
      navigate('/hospital')
    } catch (err: any) { setError(err.message) }
  }
  return <div className="login-page">
    <div className="login-brand"><img className="brand-logo" src="/logo1-cropped.png" alt="Aiera Care" /></div>
    <main className="portal-entry">
      <header className="portal-entry-head">
        <h1>Choose a portal</h1>
      </header>
      <div className="portal-card-grid">
        <form className="portal-card hospital-access-card" onSubmit={submit}>
          <div className="portal-card-icon"><ShieldCheck /></div>
          <div>
            <span className="portal-card-kicker">HOSPITAL / DOCTOR</span>
            <h2>Demo account sign in</h2>
            <p>Review patients, medical records, calls and care escalations.</p>
          </div>
          <label>Username<input value={username} autoComplete="off" onChange={e => setUsername(e.target.value)} /></label>
          <label>Password<input type="password" value={password} autoComplete="new-password" onChange={e => setPassword(e.target.value)} /></label>
          {error && <div className="form-error">{error}</div>}
          <button className="primary full" type="submit">Sign in to hospital</button>
          <div className="demo-users">Doctor demo account <span>Password: demo</span></div>
        </form>
        <NavLink className="portal-card patient-access-card" to="/patient">
          <div className="portal-card-icon"><Phone /></div>
          <div>
            <span className="portal-card-kicker">PATIENT</span>
            <h2>Call AIERA</h2>
            <p>Start a verified iPhone-style voice call with AIERA Care.</p>
            <ul className="portal-points"><li>Push-to-talk: hold Space to speak</li><li>Registered mobile number check</li><li>Escalates to your care team</li></ul>
          </div>
          <span className="portal-card-action">Start voice call <span aria-hidden="true">→</span></span>
        </NavLink>
        <NavLink className="portal-card patient-access-card" to="/patient-chat">
          <div className="portal-card-icon"><MessageSquare /></div>
          <div>
            <span className="portal-card-kicker">PATIENT</span>
            <h2>Message AIERA</h2>
            <p>Send a secure chat question and receive your doctor’s reply.</p>
            <ul className="portal-points"><li>Secure written conversation</li><li>Doctor replies appear in the same chat</li><li>Linked to your patient record</li></ul>
          </div>
          <span className="portal-card-action">Open patient chat <span aria-hidden="true">→</span></span>
        </NavLink>
        <NavLink className="portal-card patient-access-card" to="/patient-callback">
          <div className="portal-card-icon"><PhoneIncoming /></div>
          <div>
            <span className="portal-card-kicker">PATIENT</span>
            <h2>Patient Callback Console</h2>
            <p>A simulated phone that rings when your doctor responds to your phone query.</p>
            <ul className="portal-points"><li>Rings on your registered number</li><li>Patient ID confirmed before the reply</li><li>Simulated: no real call is placed</li></ul>
          </div>
          <span className="portal-card-action">Open callback console <span aria-hidden="true">→</span></span>
        </NavLink>
      </div>
    </main>
  </div>
}

function Shell({ auth, onLogout }: { auth: NonNullable<TokenState>; onLogout: () => void }) {
  const [sidebar, setSidebar] = useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [theme, setTheme] = useState<'dark' | 'light'>(() => localStorage.getItem('aiera-hospital-theme') === 'light' ? 'light' : 'dark')
  const [pendingEscalations, setPendingEscalations] = useState(0)
  const [notificationError, setNotificationError] = useState('')
  const [globalQuery, setGlobalQuery] = useState('')
  const [globalSearchError, setGlobalSearchError] = useState('')
  const navigate = useNavigate()
  const toggleTheme = () => {
    const nextTheme = theme === 'dark' ? 'light' : 'dark'
    localStorage.setItem('aiera-hospital-theme', nextTheme)
    setTheme(nextTheme)
  }
  useEffect(() => {
    let active = true
    const refresh = async () => {
      try {
        const tickets = await api('/tickets', auth.token)
        if (active) {
          setPendingEscalations(tickets.filter((ticket: any) => ticket.source === 'PHONE CALL' && ['Open', 'Assigned', 'In Review'].includes(ticket.status)).length)
          setNotificationError('')
        }
      } catch (reason) {
        if (active) setNotificationError(reason instanceof Error ? reason.message : 'Escalation notifications are unavailable.')
      }
    }
    void refresh()
    const timer = window.setInterval(() => { void refresh() }, 15000)
    return () => { active = false; window.clearInterval(timer) }
  }, [auth.token])

  const searchRecords = async (event: FormEvent) => {
    event.preventDefault()
    const query = globalQuery.trim()
    if (!query) return
    setGlobalSearchError('')
    try {
      const patients = await api(`/patients?q=${encodeURIComponent(query)}`, auth.token)
      if (patients.length) {
        navigate(`/hospital/patients/${encodeURIComponent(patients[0].id)}`)
        return
      }
      const tickets = await api(`/tickets?q=${encodeURIComponent(query)}`, auth.token)
      if (tickets.length) {
        navigate(`/hospital/tickets/${encodeURIComponent(tickets[0].id)}`)
        return
      }
      setGlobalSearchError('No patient or ticket matched that search.')
    } catch (reason) {
      setGlobalSearchError(reason instanceof Error ? reason.message : 'Search could not be completed.')
    }
  }

  const items = [
    ['/hospital', 'Overview', LayoutDashboard],
    ['/hospital/patients', 'Patients', Users],
    ['/hospital/chats', 'Patient Chats', MessageSquare],
    ['/hospital/tickets', 'Escalations', TicketCheck], ['/hospital/followups', 'Follow-ups', CalendarClock],
    ['/hospital/agents', 'Agent activity', Activity], ['/hospital/settings', 'Settings', Settings],
  ] as const
  return <div className={`app-shell${sidebarCollapsed ? ' is-collapsed' : ''}`} data-theme={theme}>
    <aside className={`sidebar${sidebar ? ' open' : ''}${sidebarCollapsed ? ' is-collapsed' : ''}`}>
      <div className="sidebar-header">
        <div className="brand brand-centered"><img className="brand-logo" src="/logo1-cropped.png" alt="Aiera Care" /><div><b>Aiera Care</b></div></div>
        <button className="sidebar-collapse-button" type="button" onClick={() => setSidebarCollapsed(value => !value)} aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-pressed={sidebarCollapsed}>
          {sidebarCollapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
        </button>
      </div>
      <nav>{items.map(([to, label, Icon]) => <NavLink key={to} to={to} onClick={() => setSidebar(false)} end={to === '/hospital'} title={label} aria-label={label}><Icon /><span className="nav-item-label">{label}{label === 'Escalations' && pendingEscalations > 0 && <b className="nav-count">{pendingEscalations}</b>}</span></NavLink>)}{['doctor', 'admin'].includes(auth.user.role) && <NavLink to="/hospital/trash" onClick={() => setSidebar(false)} title="Trash" aria-label="Trash"><Trash2 /><span className="nav-item-label">Trash</span></NavLink>}</nav>
      <div className="sidebar-footer">
        <button className="theme-toggle" type="button" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`} aria-pressed={theme === 'light'} title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          <span className="theme-toggle-icon" aria-hidden="true">{theme === 'dark' ? <Sun /> : <Moon />}</span>
        </button>
        <div className="sidebar-hospital" title="AIERA Multispeciality · OP Operations"><Building2 /><div className="sidebar-hospital-label"><span>AIERA Multispeciality</span><b>OP Operations</b></div></div>
      </div>
    </aside>
    {sidebar && <div className="sidebar-backdrop" onClick={() => setSidebar(false)} />}
    <main>
      <header className="topbar">
        <button className="icon-button menu-button" onClick={() => setSidebar(true)}><Menu /></button>
        <form className="global-search" onSubmit={searchRecords} title={globalSearchError || 'Search patients, OP ID or tickets'}>
          <Search /><input value={globalQuery} onFocus={() => setGlobalSearchError('')} onChange={event => setGlobalQuery(event.target.value)} placeholder="Search patients, OP ID or tickets" aria-label="Search patients, OP ID or tickets" />
          {globalSearchError && <span className="global-search-feedback" role="alert">{globalSearchError}</span>}
        </form>
        <div className="top-actions"><button className="icon-button notification-button" aria-label={notificationError || `${pendingEscalations} open phone escalations`} title={notificationError || `${pendingEscalations} open phone escalations`} onClick={() => navigate('/hospital/tickets')}><Bell />{pendingEscalations > 0 && <span className="notification-badge">{pendingEscalations}</span>}</button><div className="avatar">{auth.user.name.split(' ').map((n: string) => n[0]).join('').slice(0, 2)}</div><div className="user-meta"><b>{auth.user.name}</b><span>{auth.user.role}</span></div><button className="icon-button" onClick={onLogout} title="Sign out"><LogOut /></button></div>
      </header>
      <Routes>
        <Route path="" element={<Overview auth={auth} />} />
        <Route path="patients" element={<Patients auth={auth} />} />
        <Route path="patients/:id" element={<PatientDetail auth={auth} />} />
        <Route path="records" element={<Navigate to="/hospital/patients" replace />} />
        <Route path="conversations" element={<Navigate to="/hospital/patients" replace />} />
        <Route path="conversations/:id" element={<ConversationProfileRedirect auth={auth} />} />
        <Route path="doctor" element={<Navigate to="/hospital" replace />} />
        <Route path="chats" element={<PatientChats auth={auth} />} />
        <Route path="tickets/:id" element={<TicketDetail auth={auth} />} />
        <Route path="tickets" element={<Tickets auth={auth} />} />
        <Route path="followups" element={<FollowUps auth={auth} />} />
        <Route path="trash" element={<TrashPage auth={auth} />} />
        <Route path="agents" element={<Agents auth={auth} />} />
        <Route path="settings" element={<SettingsPage auth={auth} />} />
      </Routes>
    </main>
  </div>
}

function Page({ title, subtitle, actions, children }: { title: string; subtitle?: string; actions?: any; children: any }) {
  return <div className="page"><div className="page-head"><div><h1>{title}</h1>{subtitle && <p>{subtitle}</p>}</div>{actions}</div>{children}</div>
}

function Overview({ auth }: { auth: NonNullable<TokenState> }) {
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    api('/dashboard', auth.token)
      .then(result => { if (active) { setData(result); setError('') } })
      .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Hospital activity could not be loaded.') })
    return () => { active = false }
  }, [auth.token])
  return <Page title="Clinical operations" subtitle="Patient care, doctor queries and follow-up work." actions={<NavLink className="primary" to="/hospital/patients"><Plus />Register patient</NavLink>}>
    {error && <div className="empty-state" role="alert">{error}</div>}
    <div className="metric-grid">
      {[
        ['Registered patients', data?.patients ?? '—', 'Current database total'],
        ['Active OP cases', data?.active_op_cases ?? '—', 'Patients under active care'],
        ['Pending doctor queries', data?.pending_doctor_queries ?? '—', 'Patient chats awaiting review'],
        ['Phone escalations', data?.open_phone_escalations ?? '—', 'Calls requiring review'],
        ["Today's consultations", data?.today_consultations?.length ?? '—', 'Scheduled or completed today'],
        ['Upcoming follow-ups', data?.followups ?? '—', 'Due from today onward'],
      ].map((m, i) => <div className="metric" key={m[0]}><span>{m[0]}</span><div><b>{m[1]}</b>{i === 3 && <i className="alert-dot" />}</div><small>{m[2]}</small></div>)}
    </div>
    <div className="operations-grid">
      <DashboardWorklist title="Pending patient chats" count={data?.pending_chat_items?.length} empty="No patient chat queries need review." items={data?.pending_chat_items ?? []} kind="chat" />
      <DashboardWorklist title="Phone call escalations" count={data?.phone_escalation_items?.length} empty="No phone escalations are open." items={data?.phone_escalation_items ?? []} kind="phone" />
      <DashboardWorklist title="High-priority concerns" count={data?.high_priority_items?.length} empty="No high-priority concerns are open." items={data?.high_priority_items ?? []} kind="priority" />
      <DashboardWorklist title="Today's OP consultations" count={data?.today_consultations?.length} empty="No consultations are scheduled for today." items={data?.today_consultations ?? []} kind="consultation" />
      <DashboardWorklist title="Upcoming follow-ups" count={data?.upcoming_followups?.length} empty="No upcoming follow-ups." items={data?.upcoming_followups ?? []} kind="followup" />
    </div>
  </Page>
}

function DashboardWorklist({ title, count, empty, items, kind }: { title: string; count?: number; empty: string; items: any[]; kind: string }) {
  const href = (item: any) => {
    if (kind === 'chat' || kind === 'phone' || kind === 'priority') return `/hospital/tickets/${encodeURIComponent(item.id)}`
    const tab = kind === 'consultation' ? 'consultations' : 'follow-ups'
    const query = kind === 'consultation' ? `&consultation=${encodeURIComponent(item.id)}` : ''
    return `/hospital/patients/${encodeURIComponent(item.patient_id)}?tab=${tab}${query}`
  }
  return <section className="panel worklist-card">
    <div className="panel-head"><h3>{title}</h3><span>{count ?? 0}</span></div>
    {items.length ? <div className="worklist-items">{items.slice(0, 5).map((item: any) => <NavLink className="worklist-item" to={href(item)} key={item.id}>
      <div><b>{item.patient_name || item.patient_id}</b><span>{kind === 'consultation' ? `${item.department} · ${item.doctor}` : kind === 'followup' ? item.instruction : item.question}</span></div>
      <span className={`status ${item.priority === 'Critical' || item.priority === 'High' ? 'high' : ''}`}>{kind === 'phone' ? 'PHONE CALL QUERY' : kind === 'chat' ? 'PATIENT CHAT' : kind === 'priority' ? item.priority : kind === 'consultation' ? item.date : item.scheduled}</span>
    </NavLink>)}</div> : <p className="worklist-empty">{empty}</p>}
  </section>
}

function Patients({ auth }: { auth: NonNullable<TokenState> }) {
  const [searchParams, setSearchParams] = useSearchParams()
  const [rows, setRows] = useState<any[]>([])
  const [q, setQ] = useState('')
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const showArchived = searchParams.get('archived') === '1'
  const [showCreateForm, setShowCreateForm] = useState(false)
  const [savingPatient, setSavingPatient] = useState(false)
  const [createError, setCreateError] = useState('')
  const [newPatient, setNewPatient] = useState({
    id: '', op_id: '', name: '', phone: '', age: '', date_of_birth: '',
    address: '', gender: 'Not specified', language: 'English', status: 'Active',
  })
  const navigate = useNavigate()
  const load = async () => {
    try {
      const patients = await api(`/patients?q=${encodeURIComponent(q)}&include_archived=${showArchived}`, auth.token)
      setRows(patients)
      setError('')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Patients could not be loaded.')
    }
  }
  const createPatient = async (event: FormEvent) => {
    event.preventDefault()
    setSavingPatient(true)
    setCreateError('')
    try {
      const created = await api('/patients', auth.token, {
        method: 'POST',
        body: JSON.stringify({
          ...newPatient,
          age: newPatient.age ? Number(newPatient.age) : null,
        }),
      })
      setShowCreateForm(false)
      setNewPatient({
        id: '', op_id: '', name: '', phone: '', age: '', date_of_birth: '',
        address: '', gender: 'Not specified', language: 'English', status: 'Active',
      })
      await load()
      navigate(`/hospital/patients/${encodeURIComponent(created.id)}`)
    } catch (reason) {
      setCreateError(reason instanceof Error ? reason.message : 'Patient could not be registered.')
    } finally {
      setSavingPatient(false)
    }
  }
  useEffect(() => { load() }, [auth.token, showArchived])
  const filteredRows = rows.filter(patient => !status || patient.status === status)
  const canCreate = ['doctor', 'admin'].includes(auth.user.role)
  const updatePatientField = (field: string, value: string) => setNewPatient(current => ({ ...current, [field]: value }))
  const toggleArchived = () => {
    const next = new URLSearchParams(searchParams)
    if (showArchived) next.delete('archived')
    else next.set('archived', '1')
    setSearchParams(next, { replace: true })
  }
  return <Page title="Patients" subtitle="Search and manage registered OP patients" actions={<div className="page-head-actions">{canCreate && !showArchived && <button className="primary" onClick={() => { setCreateError(''); setShowCreateForm(current => !current) }}><Plus />Add patient</button>}<button className="secondary" type="button" onClick={toggleArchived}>{showArchived ? 'Hide archived' : 'Show archived'}</button><button className="secondary" onClick={load}>Search</button></div>}>
    {showCreateForm && <form className="panel patient-create-form demographic-editor" onSubmit={createPatient}>
      <div><h3>Register a patient</h3><p>Leave Patient ID and OP ID empty to create them automatically. No clinical history is created automatically.</p></div>
      <label>Patient ID<input value={newPatient.id} onChange={event => updatePatientField('id', event.target.value)} maxLength={40} placeholder="Created automatically" /></label>
      <label>OP ID<input value={newPatient.op_id} onChange={event => updatePatientField('op_id', event.target.value)} maxLength={40} placeholder="Created automatically" /></label>
      <label>Full name<input value={newPatient.name} onChange={event => updatePatientField('name', event.target.value)} minLength={2} maxLength={120} required /></label>
      <label>Contact number<input value={newPatient.phone} onChange={event => updatePatientField('phone', event.target.value)} maxLength={40} /></label>
      <label>Age<input type="number" min="0" max="130" value={newPatient.age} onChange={event => updatePatientField('age', event.target.value)} /></label>
      <label>Date of birth<input type="date" value={newPatient.date_of_birth} onChange={event => updatePatientField('date_of_birth', event.target.value)} /></label>
      <label>Gender<select value={newPatient.gender} onChange={event => updatePatientField('gender', event.target.value)}><option>Not specified</option><option>Female</option><option>Male</option><option>Other</option></select></label>
      <label>Preferred language<input value={newPatient.language} onChange={event => updatePatientField('language', event.target.value)} maxLength={40} /></label>
      <label>Address<textarea value={newPatient.address} onChange={event => updatePatientField('address', event.target.value)} maxLength={500} rows={2} /></label>
      <label>Status<select value={newPatient.status} onChange={event => updatePatientField('status', event.target.value)}><option>Active</option><option>Follow-up</option><option>High risk</option></select></label>
      {createError && <p className="form-error" role="alert">{createError}</p>}
      <div className="record-editor-actions"><button className="secondary" type="button" disabled={savingPatient} onClick={() => setShowCreateForm(false)}>Cancel</button><button className="primary" type="submit" disabled={savingPatient}>{savingPatient ? 'Registering...' : 'Register patient'}</button></div>
    </form>}
    <div className="filters"><div className="table-search"><Search /><input value={q} onChange={e => setQ(e.target.value)} onKeyDown={event => { if (event.key === 'Enter') load() }} placeholder="Search name, patient ID or OP ID" /></div><select className="secondary patient-status-filter" value={status} onChange={event => setStatus(event.target.value)} aria-label="Filter patients by status"><option value="">All statuses</option>{['Active', 'Follow-up', 'High risk'].map(value => <option key={value} value={value}>{value}</option>)}</select></div>
    {error ? <div className="empty-state" role="alert">{error}</div>
      : <div className="table-card"><table><thead><tr><th>Patient</th><th>Patient ID</th><th>Age / Gender</th><th>Phone</th><th>Language</th><th>Latest OP</th><th>Status</th><th /></tr></thead><tbody>{filteredRows.map(p => <tr key={p.id}><td><b>{p.name}</b>{p.archived_at && <small className="archive-label">Archived {p.archived_at}</small>}<small>{p.op_id}</small></td><td>{p.id}</td><td>{p.age == null ? 'Not provided' : p.age} / {p.gender}</td><td>{p.phone.replace(/(\+\d{2})\s(\d{5}).*/, '$1 ••••• $2')}</td><td>{p.language}</td><td>{p.latest_visit}</td><td><span className={`status ${p.status === 'High risk' ? 'high' : ''}`}>{p.status}</span></td><td className="row-actions"><NavLink className="row-link" to={`/hospital/patients/${encodeURIComponent(p.id)}${p.archived_at ? '?archived=1' : ''}`} aria-label={`Open ${p.name}`}><ArrowUpRight /></NavLink>{canCreate && <ArchiveButton resource="patients" recordId={p.id} archived={Boolean(p.archived_at)} token={auth.token} label="patient" onComplete={load} />}</td></tr>)}{filteredRows.length === 0 && <tr><td colSpan={8}>No patients match the selected filters.</td></tr>}</tbody></table></div>}
  </Page>
}

function PatientDetail({ auth }: { auth: NonNullable<TokenState> }) {
  const { id } = useParams()
  const [searchParams, setSearchParams] = useSearchParams()
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState('')
  const [editingDemographics, setEditingDemographics] = useState(false)
  const [activeConsultationDraft, setActiveConsultationDraft] = useState<any>(null)
  const [showFollowUpForm, setShowFollowUpForm] = useState(false)
  const navigate = useNavigate()
  const showArchived = searchParams.get('archived') === '1'
  const canEditClinical = ['doctor', 'admin'].includes(auth.user.role)
  const tabs = [
    ['overview', 'Overview', LayoutDashboard],
    ['consultations', 'OP Consultations', Stethoscope],
    ['records', 'Medical Records', ClipboardList],
    ['prescriptions', 'Prescriptions', Activity],
    ['chats', 'Patient Chats', MessageSquare],
    ['phone-conversations', 'Phone Conversations', Phone],
    ['follow-ups', 'Follow-ups', CalendarClock],
  ] as const
  const requestedTab = searchParams.get('tab')
  const activeTab = tabs.some(([key]) => key === requestedTab) ? requestedTab : 'overview'

  useEffect(() => {
    let active = true
    setData(null)
    setError('')
    if (id) {
      api(`/patients/${encodeURIComponent(id)}?include_archived=${showArchived}`, auth.token)
        .then(result => { if (active) setData(result) })
        .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Patient profile could not be loaded.') })
    }
    return () => { active = false }
  }, [id, auth.token, showArchived])

  const refreshPatient = async () => {
    if (!id) return
    try {
      setData(await api(`/patients/${encodeURIComponent(id)}?include_archived=${showArchived}`, auth.token))
      setError('')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Patient profile could not be refreshed.')
    }
  }
  const selectTab = (tab: string) => {
    const next = new URLSearchParams(searchParams)
    next.set('tab', tab)
    setSearchParams(next, { replace: true })
  }
  const toggleArchived = () => {
    const next = new URLSearchParams(searchParams)
    if (showArchived) next.delete('archived')
    else next.set('archived', '1')
    setSearchParams(next, { replace: true })
  }

  if (error && !data) return <div className="loading" role="alert">{error}</div>
  if (!data) return <div className="loading">Loading patient profile...</div>
  const patient = data.patient
  const consultations = data.consultations ?? data.visits ?? []
  const consultationDrafts = data.consultation_drafts ?? []
  const sortedConsultations = [...consultations].sort((a: any, b: any) => String(b.date || '').localeCompare(String(a.date || '')) || String(b.id).localeCompare(String(a.id), undefined, { numeric: true }))

  return <Page title="Patient profile" subtitle="One coordinated view of identity, clinical care and communications" actions={<div className="page-head-actions"><NavLink className="secondary" to="/hospital/patients"><ArrowLeft /> Patients</NavLink>{!patient.archived_at && <button className="secondary" type="button" onClick={toggleArchived}>{showArchived ? 'Hide archived' : 'Show archived'}</button>}{canEditClinical && <ArchiveButton resource="patients" recordId={patient.id} archived={Boolean(patient.archived_at)} token={auth.token} label="patient" onComplete={() => navigate(patient.archived_at ? `/hospital/patients/${encodeURIComponent(patient.id)}` : '/hospital/patients?archived=1')} onTrashComplete={() => navigate('/hospital/trash')} />}{canEditClinical && !patient.archived_at && <button className="primary" type="button" onClick={() => { selectTab('follow-ups'); setShowFollowUpForm(true) }}><CalendarClock /> Schedule follow-up</button>}</div>}>
    {error && <div className="form-error" role="alert">{error}</div>}
    <header className="patient-profile-header">
      <div className="profile-avatar">{patient.name.split(' ').map((name: string) => name[0]).join('').slice(0, 2)}</div>
      <div className="patient-profile-identity"><span className="status">{patient.status}</span><h2>{patient.name}</h2><p>Patient ID {patient.id} <span>·</span> OP ID {patient.op_id}</p></div>
      <div className="patient-profile-actions">
        <span>{patient.age == null ? 'Age not provided' : `${patient.age} years`} · {patient.gender}</span>
        {canEditClinical && !patient.archived_at && <button className="secondary" type="button" onClick={() => setEditingDemographics(current => !current)}>{editingDemographics ? 'Cancel edit' : 'Edit demographics'}</button>}
      </div>
    </header>
    {editingDemographics && <DemographicEditor patient={patient} auth={auth} onCancel={() => setEditingDemographics(false)} onSaved={async () => { setEditingDemographics(false); await refreshPatient() }} />}
    <nav className="patient-profile-tabs" aria-label="Patient record sections">
      {tabs.map(([key, label, Icon]) => <button key={key} type="button" className={activeTab === key ? 'active' : ''} onClick={() => selectTab(key)}><Icon />{label}</button>)}
    </nav>
    {activeTab === 'overview' && <PatientOverview patient={patient} data={data} consultations={sortedConsultations} />}
    {activeTab === 'consultations' && <section className="patient-section">
      <div className="section-toolbar"><div><h2>OP Consultation History</h2><p>Each entry represents a doctor visit, with its linked clinical work.</p></div>{canEditClinical && !patient.archived_at && <button className="primary" type="button" disabled={Boolean(activeConsultationDraft)} onClick={() => setActiveConsultationDraft({ create: true })}><Plus />New consultation</button>}</div>
      {consultationDrafts.length > 0 && <div className="pending-consultation-drafts"><h3>Drafts awaiting completion</h3>{consultationDrafts.map((draft: any) => <div className="pending-draft-row" key={draft.id}><div><b>{draft.consultation_date} · {draft.department}</b><span>{draft.archived_at ? `Archived ${draft.archived_at}` : draft.status === 'Pending Review' ? 'AI extraction ready for doctor review' : 'Notes saved as draft'}</span></div><div className="row-actions">{!draft.archived_at && !patient.archived_at && <button className="secondary" type="button" onClick={() => setActiveConsultationDraft(draft)}>Resume</button>}{canEditClinical && <ArchiveButton resource="drafts" recordId={draft.id} archived={Boolean(draft.archived_at)} token={auth.token} label="draft" onComplete={refreshPatient} />}</div></div>)}</div>}
      {activeConsultationDraft && <ConsultationWorkflow key={activeConsultationDraft.id || 'new'} patient={patient} consultations={sortedConsultations} records={data.records ?? []} prescriptions={data.prescriptions ?? []} tickets={data.tickets ?? []} followups={data.followups ?? []} auth={auth} draft={activeConsultationDraft.create ? undefined : activeConsultationDraft} onCancel={() => { setActiveConsultationDraft(null); void refreshPatient() }} onSaved={async () => { setActiveConsultationDraft(null); await refreshPatient() }} />}
      {sortedConsultations.length ? <div className="clinical-list consultation-timeline">{sortedConsultations.map((consultation: any) => <ConsultationCard key={consultation.id} consultation={consultation} auth={auth} canEdit={canEditClinical} highlighted={searchParams.get('consultation') === String(consultation.id)} onSaved={refreshPatient} />)}</div> : <div className="empty-state">No OP consultations have been recorded for this patient.</div>}
    </section>}
    {activeTab === 'records' && <section className="patient-section">
      <div className="section-toolbar"><div><h2>Medical Records</h2><p>Confirmed clinical records grouped by their source consultation. Pending AI extraction is kept out of this history.</p></div>{canEditClinical && !patient.archived_at && <button className="primary" type="button" onClick={() => { selectTab('consultations'); setActiveConsultationDraft({ create: true }) }}><Plus />New consultation</button>}</div>
      <MedicalRecordsTable records={data.records ?? []} consultations={sortedConsultations} patientId={patient.id} auth={auth} onSaved={refreshPatient} />
    </section>}
    {activeTab === 'prescriptions' && <section className="patient-section">
      <div className="section-toolbar"><div><h2>Prescriptions</h2><p>Medication orders from approved OP consultations. Missing strength, route or quantity are explicitly shown as not recorded.</p></div>{canEditClinical && !patient.archived_at && <button className="primary" type="button" onClick={() => { selectTab('consultations'); setActiveConsultationDraft({ create: true }) }}><Plus />New consultation</button>}</div>
      <PrescriptionsTable prescriptions={data.prescriptions ?? []} consultations={sortedConsultations} patientId={patient.id} auth={auth} onSaved={refreshPatient} />
    </section>}
    {activeTab === 'chats' && <PatientChatHistory tickets={data.tickets ?? []} auth={auth} onSaved={refreshPatient} />}
    {activeTab === 'phone-conversations' && <PhoneConversationHistory conversations={data.conversations ?? []} tickets={data.tickets ?? []} auth={auth} onSaved={refreshPatient} />}
    {activeTab === 'follow-ups' && <section className="patient-section">
      <div className="section-toolbar"><div><h2>Follow-ups</h2><p>Doctor-approved instructions and scheduled patient check-ins.</p></div>{canEditClinical && !patient.archived_at && <button className="primary" type="button" onClick={() => setShowFollowUpForm(true)}><Plus />Schedule follow-up</button>}</div>
      {showFollowUpForm && <FollowUpEditor patientId={patient.id} auth={auth} onCancel={() => setShowFollowUpForm(false)} onSaved={async () => { setShowFollowUpForm(false); await refreshPatient() }} />}
      {data.followups.length ? <div className="clinical-list">{data.followups.map((followup: any) => <FollowUpCard key={followup.id} followup={followup} auth={auth} onSaved={refreshPatient} />)}</div> : <div className="empty-state">No follow-ups are scheduled.</div>}
    </section>}
  </Page>
}

function PatientOverview({ patient, data, consultations }: { patient: any; data: any; consultations: any[] }) {
  const historyCount = data.records.filter((record: any) => (record.record_type || '').toLowerCase().includes('history')).length
  return <div className="patient-overview-grid">
    <section className="panel patient-info-panel"><h3>Patient information</h3><dl>
      <dt>Contact</dt><dd>{patient.phone || 'Not provided'}</dd>
      <dt>Date of birth / age</dt><dd>{patient.date_of_birth || 'Not provided'} · {patient.age == null ? 'Age not provided' : `${patient.age} years`}</dd>
      <dt>Gender / language</dt><dd>{patient.gender} · {patient.language}</dd>
      <dt>Address</dt><dd>{patient.address || 'Not provided'}</dd>
      <dt>Registered</dt><dd>{patient.registered || 'Not provided'}</dd>
    </dl></section>
    <section className="panel patient-info-panel"><h3>Clinical summary</h3><dl>
      <dt>Current status</dt><dd><span className="status">{patient.status}</span></dd>
      <dt>Allergies</dt><dd className={patient.allergies ? 'warning' : ''}>{patient.allergies || 'None recorded'}</dd>
      <dt>OP consultations</dt><dd>{consultations.length}</dd>
      <dt>Medical history entries</dt><dd>{historyCount}</dd>
      <dt>Open patient queries</dt><dd>{data.tickets.filter((ticket: any) => !['Resolved', 'Closed'].includes(ticket.status)).length}</dd>
    </dl></section>
  </div>
}

function DemographicEditor({ patient, auth, onCancel, onSaved }: { patient: any; auth: NonNullable<TokenState>; onCancel: () => void; onSaved: () => void | Promise<void> }) {
  const [draft, setDraft] = useState({ ...patient })
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const setField = (field: string, value: string) => setDraft((current: any) => ({ ...current, [field]: value }))
  const save = async (event: FormEvent) => {
    event.preventDefault()
    setSaving(true)
    setError('')
    try {
      await api(`/patients/${encodeURIComponent(patient.id)}/demographics`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({
          name: draft.name.trim(), phone: draft.phone?.trim() || '', age: draft.age === '' || draft.age == null ? null : Number(draft.age),
          date_of_birth: draft.date_of_birth?.trim() || '', gender: draft.gender?.trim() || '', address: draft.address?.trim() || '',
          status: draft.status?.trim() || '',
        }),
      })
      await onSaved()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Patient demographics could not be saved.')
    } finally {
      setSaving(false)
    }
  }
  return <form className="panel demographic-editor patient-demographic-editor" onSubmit={save}>
    <h3>Edit patient demographics</h3>
    <label>Full name<input value={draft.name || ''} onChange={event => setField('name', event.target.value)} required /></label>
    <label>Contact number<input value={draft.phone || ''} onChange={event => setField('phone', event.target.value)} /></label>
    <label>Age<input type="number" min="0" max="130" value={draft.age ?? ''} onChange={event => setField('age', event.target.value)} /></label>
    <label>Date of birth<input type="date" value={draft.date_of_birth || ''} onChange={event => setField('date_of_birth', event.target.value)} /></label>
    <label>Gender<select value={draft.gender || ''} onChange={event => setField('gender', event.target.value)}><option>Not specified</option><option>Female</option><option>Male</option><option>Other</option></select></label>
    <label>Status<select value={draft.status || 'Active'} onChange={event => setField('status', event.target.value)}><option>Active</option><option>Follow-up</option><option>High risk</option><option>Discharged</option></select></label>
    <label>Address<textarea value={draft.address || ''} onChange={event => setField('address', event.target.value)} maxLength={500} rows={2} /></label>
    {error && <p className="form-error" role="alert">{error}</p>}
    <div className="record-editor-actions"><button className="secondary" type="button" disabled={saving} onClick={onCancel}>Cancel</button><button className="primary" type="submit" disabled={saving}>{saving ? 'Saving...' : 'Save demographics'}</button></div>
  </form>
}

const consultationSections = [
  ['presenting_complaints', 'Presenting Complaint'],
  ['symptoms', 'Symptoms'],
  ['clinical_findings', 'Clinical Findings'],
  ['diagnoses', 'Diagnosis'],
  ['treatments', 'Treatment'],
  ['prescriptions', 'Prescriptions'],
  ['allergies', 'Allergies'],
  ['instructions', 'Doctor Instructions'],
  ['follow_up_recommendations', 'Follow-up'],
] as const

function ConsultationWorkflow({ patient, consultations, records, prescriptions, tickets, followups, auth, draft, onCancel, onSaved }: { patient: any; consultations: any[]; records: any[]; prescriptions: any[]; tickets: any[]; followups: any[]; auth: NonNullable<TokenState>; draft?: any; onCancel: () => void; onSaved: () => void | Promise<void> }) {
  const [draftId, setDraftId] = useState(draft?.id || '')
  const [date, setDate] = useState(draft?.consultation_date || new Date().toISOString().slice(0, 10))
  const [department, setDepartment] = useState(draft?.department || 'Doctor Consultation')
  const [notes, setNotes] = useState<string>(draft?.clinical_notes || '')
  const [extraction, setExtraction] = useState<any>(draft?.review?.reviewed_extraction || draft?.extraction || null)
  const [sourceExtraction, setSourceExtraction] = useState<any>(draft?.extraction || null)
  const [decisions, setDecisions] = useState<Record<string, string>>(draft?.review?.section_decisions || {})
  const [busy, setBusy] = useState(false)
  const [autoSaving, setAutoSaving] = useState(false)
  const [creatingDraft, setCreatingDraft] = useState(!draft?.id)
  const [dictating, setDictating] = useState(false)
  const [startingDictation, setStartingDictation] = useState(false)
  const [processingAudio, setProcessingAudio] = useState(false)
  const [transcribing, setTranscribing] = useState(false)
  const [dictationCompleted, setDictationCompleted] = useState(false)
  const [recordingSeconds, setRecordingSeconds] = useState(0)
  const [recordedAudio, setRecordedAudio] = useState<Blob | null>(null)
  const [uncertainWords, setUncertainWords] = useState<string[]>([])
  const [error, setError] = useState('')
  const requestKey = useRef(typeof crypto !== 'undefined' && crypto.randomUUID ? crypto.randomUUID() : `consult-${Date.now()}-${Math.random().toString(16).slice(2)}`)
  const draftCreation = useRef<Promise<any> | null>(null)
  const mediaRecorder = useRef<MediaRecorder | null>(null)
  const mediaStream = useRef<MediaStream | null>(null)
  const dictationSession = useRef(0)
  const dictationRequest = useRef<AbortController | null>(null)
  const recordingStartedAt = useRef<number | null>(null)
  const dictationCancelled = useRef(false)

  const requestDraft = () => {
    if (!draftCreation.current) {
      draftCreation.current = api(`/patients/${encodeURIComponent(patient.id)}/consultation-drafts`, auth.token, {
        method: 'POST',
        body: JSON.stringify({ request_key: requestKey.current, date, department }),
      }).catch(reason => {
        draftCreation.current = null
        throw reason
      })
    }
    return draftCreation.current
  }

  const acceptDraft = (result: any) => {
    setDraftId(result.id)
    if (result.extraction) setExtraction(result.extraction)
  }

  useEffect(() => {
    if (draftId) return
    let active = true
    setCreatingDraft(true)
    const pending = requestDraft()
    pending.then(result => {
      if (active) acceptDraft(result)
    }).catch(reason => {
      if (active) setError(reason instanceof Error ? reason.message : 'Consultation draft could not be started.')
    }).finally(() => {
      if (active) setCreatingDraft(false)
    })
    return () => { active = false }
  }, [patient.id, auth.token, draftId])

  const retryDraftCreation = async () => {
    setError('')
    setCreatingDraft(true)
    try {
      acceptDraft(await requestDraft())
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Consultation draft could not be started.')
    } finally {
      setCreatingDraft(false)
    }
  }

  useEffect(() => {
    if (!draftId) return
    const timer = window.setTimeout(() => {
      setAutoSaving(true)
      api(`/consultation-drafts/${encodeURIComponent(draftId)}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({ clinical_notes: notes, date, department }),
      }).catch(reason => {
        setError(reason instanceof Error ? `Draft autosave failed: ${reason.message}` : 'Consultation draft autosave failed.')
      }).finally(() => setAutoSaving(false))
    }, 700)
    return () => window.clearTimeout(timer)
  }, [draftId, notes, date, department, auth.token])

  useEffect(() => {
    if (!dictating || recordingStartedAt.current === null) return
    const updateElapsed = () => {
      if (recordingStartedAt.current !== null) {
        setRecordingSeconds(Math.floor((Date.now() - recordingStartedAt.current) / 1000))
      }
    }
    updateElapsed()
    const timer = window.setInterval(updateElapsed, 250)
    return () => window.clearInterval(timer)
  }, [dictating])

  useEffect(() => () => {
    dictationSession.current += 1
    dictationRequest.current?.abort()
    dictationRequest.current = null
    const recorder = mediaRecorder.current
    if (recorder?.state === 'recording') {
      recorder.ondataavailable = null
      recorder.onstop = null
      recorder.stop()
    }
    mediaStream.current?.getTracks().forEach(track => track.stop())
    mediaRecorder.current = null
    mediaStream.current = null
  }, [])

  const saveDraft = async () => {
    if (!draftId) {
      setError('The consultation draft is still being created. Try again in a moment.')
      return false
    }
    setBusy(true)
    setError('')
    try {
      const body: any = { clinical_notes: notes, date, department }
      if (extraction) {
        body.reviewed_extraction = extraction
        body.section_decisions = decisions
      }
      const saved = await api(`/consultation-drafts/${encodeURIComponent(draftId)}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify(body),
      })
      setExtraction(saved.review?.reviewed_extraction || saved.extraction || extraction)
      return true
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Consultation draft could not be saved.')
      return false
    } finally {
      setBusy(false)
    }
  }

  const processNotes = async (event: FormEvent) => {
    event.preventDefault()
    if (!draftId) return
    setBusy(true)
    setError('')
    try {
      await api(`/consultation-drafts/${encodeURIComponent(draftId)}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({ clinical_notes: notes, date, department }),
      })
      const result = await api(`/consultation-drafts/${encodeURIComponent(draftId)}/extract`, auth.token, {
        method: 'POST',
        body: JSON.stringify({ clinical_notes: notes }),
      })
      setExtraction(result.extraction)
      setSourceExtraction(result.extraction)
      setDecisions({})
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Clinical note extraction failed.')
    } finally {
      setBusy(false)
    }
  }

  const editSection = (section: string, value: any) => {
    setExtraction((current: any) => ({ ...current, [section]: value }))
    setDecisions((current: Record<string, string>) => {
      const next = { ...current }
      delete next[section]
      return next
    })
  }

  const decideSection = (section: string, decision: 'approved' | 'rejected') => {
    setDecisions((current: Record<string, string>) => ({ ...current, [section]: decision }))
  }

  const transcribeRecording = async (blob: Blob, sessionId: number) => {
    let controller: AbortController | null = null
    setProcessingAudio(true)
    setDictationCompleted(false)
    setError('')
    try {
      if (!blob.size) throw new Error('No audio was captured. Try dictating again or type your notes.')
      if (blob.size > 12 * 1024 * 1024) throw new Error('This recording is too large to transcribe. Discard it and record a shorter note.')
      const mimeType = blob.type.split(';', 1)[0].trim().toLowerCase()
      const extensions: Record<string, string> = {
        'audio/webm': 'webm',
        'video/webm': 'webm',
        'audio/ogg': 'ogg',
        'application/ogg': 'ogg',
        'audio/mp4': 'mp4',
        'video/mp4': 'mp4',
        'audio/wav': 'wav',
        'audio/wave': 'wav',
        'audio/x-wav': 'wav',
        'audio/x-m4a': 'm4a',
        'audio/m4a': 'm4a',
      }
      const extension = extensions[mimeType]
      if (!extension) throw new Error(`The browser recorded an unsupported audio type${mimeType ? ` (${mimeType})` : ''}. Discard it and try another browser or type your notes.`)

      const form = new FormData()
      form.append('audio', blob, `consultation.${extension}`)
      setProcessingAudio(false)
      setTranscribing(true)
      controller = new AbortController()
      dictationRequest.current = controller
      const response = await fetch(`${API}/consultation-drafts/${encodeURIComponent(draftId)}/transcribe`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${auth.token}` },
        body: form,
        signal: controller.signal,
      })
      let result: any
      try {
        result = await response.json()
      } catch {
        throw new Error(`Speech transcription failed (HTTP ${response.status}).`)
      }
      if (!response.ok) throw new Error(result.detail || `Speech transcription failed (HTTP ${response.status}).`)
      const transcript = String(result.text || '').trim()
      if (!transcript) throw new Error('No speech could be recognized. Your recording is preserved; retry or record again.')
      if (sessionId !== dictationSession.current) return
      setNotes((current: string) => {
        const existing = current.trimEnd()
        return `${existing}${existing ? '\n' : ''}${transcript}`
      })
      setUncertainWords(Array.isArray(result.uncertain_words) ? result.uncertain_words : [])
      setRecordedAudio(null)
      setDictationCompleted(true)
      setError('')
    } catch (reason) {
      if (sessionId !== dictationSession.current) return
      setError(controller?.signal.aborted
        ? 'Transcription was cancelled. Your recording is preserved; retry it or discard it.'
        : reason instanceof Error ? reason.message : 'Speech transcription failed. Your recording is preserved; retry it or discard it.')
    } finally {
      if (controller && dictationRequest.current === controller) dictationRequest.current = null
      if (sessionId === dictationSession.current) {
        setProcessingAudio(false)
        setTranscribing(false)
      }
    }
  }

  const startDictation = async () => {
    if (dictating || processingAudio || transcribing || startingDictation || recordedAudio) return
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Audio recording is not supported in this browser. You can continue typing consultation notes.')
      return
    }
    setError('')
    setStartingDictation(true)
    let stream: MediaStream | null = null
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      })
      const formats = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/webm', 'audio/mp4']
      const mimeType = formats.find(format => MediaRecorder.isTypeSupported(format))
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
      const chunks: Blob[] = []
      const sessionId = ++dictationSession.current
      dictationCancelled.current = false
      setRecordingSeconds(0)
      setRecordedAudio(null)
      setUncertainWords([])
      setDictationCompleted(false)
      mediaStream.current = stream
      mediaRecorder.current = recorder
      recorder.ondataavailable = event => {
        if (event.data.size) chunks.push(event.data)
      }
      recorder.onerror = () => {
        setError('Recording was interrupted. Finalizing any audio captured so far…')
        if (recorder.state === 'recording') recorder.stop()
      }
      recorder.onstop = () => {
        stream?.getTracks().forEach(track => track.stop())
        mediaStream.current = null
        mediaRecorder.current = null
        recordingStartedAt.current = null
        setDictating(false)
        if (dictationCancelled.current || sessionId !== dictationSession.current) {
          setProcessingAudio(false)
          return
        }
        const actualMimeType = recorder.mimeType || chunks.find(chunk => chunk.type)?.type || ''
        const blob = new Blob(chunks, actualMimeType ? { type: actualMimeType } : undefined)
        if (!blob.size) {
          setProcessingAudio(false)
          setError('No audio was captured. Check the microphone and try again.')
          return
        }
        setRecordedAudio(blob)
        void transcribeRecording(blob, sessionId)
      }
      recorder.start()
      recordingStartedAt.current = Date.now()
      setExtraction(null)
      setSourceExtraction(null)
      setDecisions({})
      setDictating(true)
      setStartingDictation(false)
    } catch (reason) {
      stream?.getTracks().forEach(track => track.stop())
      recordingStartedAt.current = null
      mediaStream.current = null
      mediaRecorder.current = null
      setDictating(false)
      setStartingDictation(false)
      setError(reason instanceof Error ? `Voice dictation could not start: ${reason.message}` : 'Voice dictation could not start. Check microphone permission and try again.')
    }
  }

  const stopDictation = () => {
    const recorder = mediaRecorder.current
    if (!recorder || recorder.state !== 'recording') return
    setDictating(false)
    setProcessingAudio(true)
    try {
      recorder.stop()
    } catch (reason) {
      setProcessingAudio(false)
      setError(reason instanceof Error ? `Recording could not be finalized: ${reason.message}` : 'Recording could not be finalized. Your notes are unchanged.')
    }
  }

  const cancelDictation = () => {
    if (dictating) {
      dictationCancelled.current = true
      dictationSession.current += 1
      const recorder = mediaRecorder.current
      setDictating(false)
      setProcessingAudio(false)
      setRecordedAudio(null)
      setError('')
      recordingStartedAt.current = null
      if (recorder && recorder.state === 'recording') {
        recorder.stop()
      } else {
        mediaStream.current?.getTracks().forEach(track => track.stop())
        mediaStream.current = null
        mediaRecorder.current = null
      }
      return
    }
    if (processingAudio || transcribing) {
      dictationSession.current += 1
      dictationRequest.current?.abort()
      dictationRequest.current = null
      setProcessingAudio(false)
      setTranscribing(false)
      if (recordedAudio) setError('Transcription was cancelled. Your recording is preserved; retry it or discard it.')
    }
  }

  const retryTranscription = () => {
    if (!recordedAudio || processingAudio || transcribing) return
    const sessionId = ++dictationSession.current
    void transcribeRecording(recordedAudio, sessionId)
  }

  const discardRecording = () => {
    setRecordedAudio(null)
    setError('')
    setDictationCompleted(false)
    setUncertainWords([])
  }

  const approveConsultation = async (reviewedExtraction = extraction, sectionDecisions = decisions) => {
    if (!draftId || !extraction) return
    for (const [section] of consultationSections) {
      const originalValues = sourceExtraction?.[section] || []
      const reviewedValues = reviewedExtraction?.[section] || []
      if ((originalValues?.length || reviewedValues.length) && !sectionDecisions[section]) {
        setError(`Review and approve or reject ${section.replaceAll('_', ' ')} before submitting.`)
        return
      }
      if (reviewedValues.length && !['approved', 'rejected'].includes(sectionDecisions[section])) {
        setError(`Approve or remove the ${section.replaceAll('_', ' ')} values before submitting.`)
        return
      }
    }
    const submittedExtraction = { ...reviewedExtraction }
    for (const [section] of consultationSections) {
      if (sectionDecisions[section] === 'rejected') submittedExtraction[section] = []
    }
    setBusy(true)
    setError('')
    try {
      await api(`/consultation-drafts/${encodeURIComponent(draftId)}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({
          clinical_notes: notes,
          date,
          department,
          reviewed_extraction: submittedExtraction,
          section_decisions: sectionDecisions,
        }),
      })
      await api(`/consultation-drafts/${encodeURIComponent(draftId)}/approve`, auth.token, {
        method: 'POST',
        body: JSON.stringify({ section_decisions: sectionDecisions, reviewed_extraction: submittedExtraction }),
      })
      await onSaved()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Consultation could not be approved.')
    } finally {
      setBusy(false)
    }
  }

  const rejectDraft = async () => {
    if (!draftId) return
    setBusy(true)
    setError('')
    try {
      await api(`/consultation-drafts/${encodeURIComponent(draftId)}/reject`, auth.token, { method: 'POST' })
      await onCancel()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Consultation draft could not be rejected.')
    } finally {
      setBusy(false)
    }
  }

  const approveAllSections = () => {
    const approvedDecisions = Object.fromEntries(consultationSections.map(([section]) => [section, 'approved'])) as Record<string, 'approved'>
    setDecisions(approvedDecisions)
    void approveConsultation(extraction, approvedDecisions)
  }

  const previousConsultations = [...consultations].sort((a, b) => String(b.date).localeCompare(String(a.date)) || String(b.id).localeCompare(String(a.id), undefined, { numeric: true }))
  const openQueries = tickets.filter(ticket => !['Resolved', 'Closed'].includes(ticket.status))
  const confirmedAllergies = records.filter(record => /allerg/i.test(`${record.record_type || ''} ${record.title || ''}`))
  const sortedPrescriptions = [...prescriptions].sort((a, b) => String(b.issued_at || b.date || '').localeCompare(String(a.issued_at || a.date || '')))
  const sortedRecords = [...records].sort((a, b) => String(b.date || '').localeCompare(String(a.date || '')))
  const sortedFollowups = [...followups].sort((a, b) => String(b.scheduled || '').localeCompare(String(a.scheduled || '')))
  const recordingDuration = `${String(Math.floor(recordingSeconds / 60)).padStart(2, '0')}:${String(recordingSeconds % 60).padStart(2, '0')}`
  const dictationStatus = dictating
    ? `Recording · ${recordingDuration}`
    : processingAudio
      ? 'Processing audio…'
      : transcribing
        ? 'Transcribing locally…'
        : dictationCompleted
          ? 'Transcription complete · review and edit the notes.'
          : recordedAudio
            ? 'Recording retained · retry transcription or discard it.'
            : 'Local dictation · audio is processed on this server.'

  return <div className="consultation-workflow">
    <aside className="panel consultation-history">
      <h3>Patient history</h3>
      <p className="history-context-label">Previously approved records · historical</p>
      <div className="history-context-group"><b>Confirmed allergies</b>
        {patient.allergies && <div className="history-consultation"><strong>Patient allergy record</strong><span>{patient.allergies}</span></div>}
        {confirmedAllergies.slice(0, 3).map((record: any) => <div className="history-consultation" key={record.id}><strong>{record.title || record.details || 'Allergy'}</strong><span>{record.date} · Approved medical record</span></div>)}
        {!patient.allergies && !confirmedAllergies.length && <span>None recorded.</span>}
      </div>
      <div className="history-context-group"><b>Previous consultations</b>
        {previousConsultations.length ? previousConsultations.slice(0, 5).map((visit: any) => <div className="history-consultation" key={visit.id}><strong>{visit.date} · {visit.reason || visit.diagnosis || 'OP consultation'}</strong><span>{visit.department} · {visit.doctor || 'Doctor not recorded'} · OP ID {visit.op_id}</span>{visit.diagnosis && <span>Diagnosis: {visit.diagnosis}</span>}{visit.instructions && <span>Approved instructions: {visit.instructions}</span>}</div>) : <span>No previous consultations.</span>}
        {previousConsultations.length > 5 && <NavLink to={`/hospital/patients/${encodeURIComponent(patient.id)}?tab=consultations`}>View all consultations</NavLink>}
      </div>
      <div className="history-context-group"><b>Previous prescriptions</b>
        {sortedPrescriptions.length ? sortedPrescriptions.slice(0, 5).map((item: any) => <div className="history-consultation" key={item.id}><strong>{item.medication}</strong><span>{item.issued_at || item.date} · {[item.dosage, item.frequency, item.duration].filter(Boolean).join(' · ')}</span></div>) : <span>None recorded.</span>}
        {sortedPrescriptions.length > 5 && <NavLink to={`/hospital/patients/${encodeURIComponent(patient.id)}?tab=prescriptions`}>View all prescriptions</NavLink>}
      </div>
      <div className="history-context-group"><b>Relevant medical records</b>
        {sortedRecords.length ? sortedRecords.slice(0, 5).map((record: any) => <div className="history-consultation" key={record.id}><strong>{record.title || record.record_type}</strong><span>{record.date} · {record.details} · Approved record</span></div>) : <span>None recorded.</span>}
        {sortedRecords.length > 5 && <NavLink to={`/hospital/patients/${encodeURIComponent(patient.id)}?tab=records`}>View all medical records</NavLink>}
      </div>
      <div className="history-context-group"><b>Follow-up status</b>
        {sortedFollowups.length ? sortedFollowups.slice(0, 4).map((item: any) => <div className="history-consultation" key={item.id}><strong>{item.completion || 'Pending'}</strong><span>{item.scheduled || 'Date not recorded'} · {item.instruction || 'Scheduled patient follow-up'} · Reminder {item.reminder || 'not recorded'}</span></div>) : <span>No follow-ups recorded.</span>}
      </div>
      <div className="history-context-group"><b>Open patient queries</b>
        {openQueries.length ? openQueries.slice(0, 4).map((ticket: any) => <NavLink key={ticket.id} to={`/hospital/tickets/${encodeURIComponent(ticket.id)}`}>{ticket.source === 'PHONE CALL' ? 'PHONE CALL QUERY' : 'PATIENT CHAT'} · {ticket.question}</NavLink>) : <span>No open patient queries.</span>}
      </div>
    </aside>
    <div className="consultation-workflow-main">
      <form className="panel clinical-editor consultation-note-editor" onSubmit={processNotes}>
        <div className="consultation-editor-heading"><div><h3>{extraction ? 'Review OP consultation' : 'New OP consultation'}</h3><span>{draftId ? `Draft ${draftId} · ${extraction ? 'Pending Review' : autoSaving ? 'Saving…' : 'Draft saved'}` : creatingDraft ? 'Connecting to the consultation service…' : 'Consultation draft not connected'}</span></div></div>
        <div className="consultation-form-meta"><label>Consultation date<input type="date" value={date} onChange={event => setDate(event.target.value)} required /></label><label>Department<input value={department} onChange={event => setDepartment(event.target.value)} maxLength={120} required /></label></div>
        <label>Doctor's consultation notes<textarea value={notes} onChange={event => { setNotes(event.target.value); setExtraction(null); setSourceExtraction(null); setDecisions({}) }} disabled={dictating || processingAudio || transcribing} maxLength={20000} rows={8} placeholder="Document the patient's presentation, findings, diagnosis, prescriptions and approved instructions. Only explicitly documented details will be extracted." required /></label>
        <div className="consultation-toolbar">
          <span className={`dictation-status${dictating ? ' recording' : dictationCompleted ? ' completed' : ''}`} role="status">{dictating && <i className="dictation-recording-indicator" aria-hidden="true" />}{dictationStatus}</span>
          <div className="dictation-controls">
            {dictating
              ? <><button className="secondary active" type="button" onClick={stopDictation}>Stop</button><button className="secondary" type="button" onClick={cancelDictation}>Cancel</button></>
              : processingAudio || transcribing
                ? <button className="secondary" type="button" onClick={cancelDictation}>Cancel processing</button>
                : <>
                  <button className="secondary" type="button" onClick={startDictation} disabled={startingDictation || busy || !draftId || Boolean(recordedAudio)}>{startingDictation ? 'Starting microphone…' : 'Dictate notes'}</button>
                  {recordedAudio && !dictationCompleted && <><button className="secondary" type="button" onClick={retryTranscription} disabled={busy}>Retry transcription</button><button className="secondary" type="button" onClick={discardRecording} disabled={busy}>Discard recording</button></>}
                </>}
          </div>
        </div>
        {uncertainWords.length > 0 && <div className="dictation-review-warning" role="status"><b>Verify low-confidence words before processing</b><span>{uncertainWords.join(' · ')}</span></div>}
        {error && <div className="form-error workflow-error" role="alert"><span>{error}</span>{!draftId && !creatingDraft && <><small>Your notes are still only in this page. They have not been saved to the patient record.</small><button className="secondary" type="button" onClick={retryDraftCreation}>Retry connection</button></>}</div>}
        <div className="record-editor-actions">
          <button className="secondary" type="button" disabled={busy || dictating || processingAudio || transcribing || !draftId} onClick={saveDraft}>Save draft</button>
          <button className="secondary" type="button" disabled={busy || dictating || processingAudio || transcribing} onClick={async () => { if (!draftId) { if (!notes.trim() || window.confirm('Close without saving these notes?')) await onCancel(); return } if (await saveDraft()) await onCancel() }}>Close</button>
          <button className="primary" type="submit" disabled={busy || dictating || processingAudio || transcribing || !draftId}>{busy ? 'Processing...' : 'Structure notes with AI'}</button>
        </div>
      </form>
      {extraction && <section className="panel extraction-review">
        <div className="extraction-review-heading"><div><h3>Review extracted consultation</h3><p>Compare each editable section with the doctor's notes. Only approved information becomes clinical history.</p></div><div className="extraction-review-top-actions"><button className="secondary reject-extraction" type="button" disabled={busy} onClick={rejectDraft}>Reject extraction</button><button className="primary" type="button" disabled={busy} onClick={approveAllSections}>{busy ? 'Saving...' : 'Approve all & save'}</button></div></div>
        {consultationSections.map(([section, title]) => {
          const values = extraction[section] || []
          const decision = decisions[section] || 'pending'
          return <div className="extraction-section" key={section}>
            <header><div><h4>{title}</h4><span>{values.length ? `${values.length} item${values.length === 1 ? '' : 's'}` : 'No information extracted'}</span></div><label className={`review-status-select ${decision}`}><select aria-label={`Review status for ${title}`} value={decision} onChange={event => event.target.value === 'pending' ? setDecisions(current => { const next = { ...current }; delete next[section]; return next }) : decideSection(section, event.target.value as 'approved' | 'rejected')}><option value="pending">Pending review</option><option value="approved">Approved</option><option value="rejected">Rejected</option></select></label></header>
            {section === 'prescriptions' ? <div className="extracted-prescriptions">{values.length ? values.map((prescription: any, index: number) => <div className="extracted-prescription" key={`${index}-${prescription.medication}`}><label>Medication<input value={prescription.medication} onChange={event => editSection(section, values.map((entry: any, itemIndex: number) => itemIndex === index ? { ...entry, medication: event.target.value } : entry))} /></label><label>Dosage<input value={prescription.dosage} onChange={event => editSection(section, values.map((entry: any, itemIndex: number) => itemIndex === index ? { ...entry, dosage: event.target.value } : entry))} /></label><label>Frequency<input value={prescription.frequency} onChange={event => editSection(section, values.map((entry: any, itemIndex: number) => itemIndex === index ? { ...entry, frequency: event.target.value } : entry))} /></label><label>Duration<input value={prescription.duration} onChange={event => editSection(section, values.map((entry: any, itemIndex: number) => itemIndex === index ? { ...entry, duration: event.target.value } : entry))} /></label><label>Instructions<input value={prescription.instructions} onChange={event => editSection(section, values.map((entry: any, itemIndex: number) => itemIndex === index ? { ...entry, instructions: event.target.value } : entry))} /></label><button className="text-button" type="button" onClick={() => editSection(section, values.filter((_: any, itemIndex: number) => itemIndex !== index))}>Remove prescription</button></div>) : <p className="empty-section-note">No medication was extracted from these notes.</p>}<button className="text-button add-prescription" type="button" onClick={() => editSection(section, [...values, { medication: '', dosage: '', frequency: '', duration: '', instructions: '' }])}>Add doctor-entered prescription</button></div> : <textarea aria-label={title} value={values.join('\n')} onChange={event => editSection(section, event.target.value.split('\n').map((item: string) => item.trim()).filter(Boolean))} rows={Math.min(5, Math.max(2, values.length))} placeholder="One item per line" />}
          </div>
        })}
        <div className="record-editor-actions"><button className="secondary" type="button" disabled={busy} onClick={saveDraft}>Save review progress</button><button className="primary" type="button" disabled={busy} onClick={approveConsultation}>{busy ? 'Saving...' : 'Approve consultation'}</button></div>
      </section>}
      {!extraction && draftId && <button className="text-button reject-draft-button" type="button" disabled={busy} onClick={rejectDraft}>Reject consultation draft</button>}
    </div>
  </div>
}

function ConsultationEditor({ auth, consultation, onCancel, onSaved }: { auth: NonNullable<TokenState>; consultation: any; onCancel: () => void; onSaved: () => void | Promise<void> }) {
  const [date, setDate] = useState(consultation.date?.slice(0, 10) || new Date().toISOString().slice(0, 10))
  const [department, setDepartment] = useState(consultation.department || 'Doctor Consultation')
  const [reason, setReason] = useState(consultation.reason || '')
  const [notes, setNotes] = useState(consultation.clinical_notes || consultation.summary || '')
  const [diagnosis, setDiagnosis] = useState(consultation.diagnosis || '')
  const [instructions, setInstructions] = useState(consultation.instructions || '')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const save = async (event: FormEvent) => {
    event.preventDefault()
    setSaving(true)
    setError('')
    try {
      const body = { date, department: department.trim(), reason: reason.trim(), clinical_notes: notes.trim(), diagnosis: diagnosis.trim(), instructions: instructions.trim() }
      await api(`/consultations/${consultation.id}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify(body),
      })
      await onSaved()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'OP consultation could not be saved.')
    } finally {
      setSaving(false)
    }
  }
  return <form className="panel clinical-editor" onSubmit={save}>
    <h3>Update OP consultation</h3>
    <label>Consultation date<input type="date" value={date} onChange={event => setDate(event.target.value)} required /></label>
    <label>Department<input value={department} onChange={event => setDepartment(event.target.value)} maxLength={120} required /></label>
    <label>Reason for visit<textarea value={reason} onChange={event => setReason(event.target.value)} maxLength={2000} rows={2} required /></label>
    <label>Clinical notes<textarea value={notes} onChange={event => setNotes(event.target.value)} maxLength={10000} rows={4} /></label>
    <label>Diagnosis (if recorded)<textarea value={diagnosis} onChange={event => setDiagnosis(event.target.value)} maxLength={2000} rows={2} /></label>
    <label>Doctor-approved instructions<textarea value={instructions} onChange={event => setInstructions(event.target.value)} maxLength={5000} rows={2} /></label>
    {error && <p className="form-error" role="alert">{error}</p>}
    <div className="record-editor-actions"><button className="secondary" type="button" disabled={saving} onClick={onCancel}>Cancel</button><button className="primary" type="submit" disabled={saving}>{saving ? 'Saving...' : 'Save consultation'}</button></div>
  </form>
}

function formatConsultationDate(value: string) {
  const dateValue = String(value || '').slice(0, 10)
  const dateParts = /^(\d{4})-(\d{2})-(\d{2})$/.exec(dateValue)
  const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
  if (!dateParts) return dateValue || 'Date not recorded'
  const monthName = monthNames[Number(dateParts[2]) - 1]
  return monthName ? `${dateParts[3]} ${monthName} ${dateParts[1]}` : dateValue
}

function groupClinicalRows(items: any[], consultations: any[], dateField: 'date' | 'issued_at') {
  const encounterById = new Map(consultations.map(consultation => [String(consultation.id), consultation]))
  const grouped = new Map<string, { title: string; date: string; consultation?: any; items: any[] }>()
  for (const item of items) {
    const consultation = item.consultation_id == null ? undefined : encounterById.get(String(item.consultation_id))
    const date = String(consultation?.date || item[dateField] || '').slice(0, 10)
    const key = consultation ? `consultation-${consultation.id}` : `unlinked-${date || 'undated'}`
    const title = consultation
      ? `${formatConsultationDate(consultation.date)} - ${consultation.reason || consultation.diagnosis || 'OP consultation'}`
      : `No linked consultation - ${formatConsultationDate(date)}`
    const group = grouped.get(key) || { title, date, consultation, items: [] }
    group.items.push(item)
    grouped.set(key, group)
  }
  return [...grouped.entries()]
    .sort(([leftKey, left], [rightKey, right]) =>
      right.date.localeCompare(left.date) ||
      String(right.consultation?.id || rightKey).localeCompare(String(left.consultation?.id || leftKey), undefined, { numeric: true }))
    .map(([key, group]) => ({ key, ...group }))
}

function MedicalRecordsTable({ records, consultations, patientId, auth, onSaved }: { records: any[]; consultations: any[]; patientId: string; auth: NonNullable<TokenState>; onSaved: () => void | Promise<void> }) {
  const [query, setQuery] = useState('')
  const [recordType, setRecordType] = useState('')
  const types = [...new Set(records.map(record => String(record.record_type || 'Other')))].sort((a, b) => a.localeCompare(b))
  const filtered = records.filter(record => {
    const searchText = [record.title, record.record_type, record.details, record.source, record.author, record.consultation_id, record.date].join(' ').toLowerCase()
    return (!recordType || (record.record_type || 'Other') === recordType) && searchText.includes(query.trim().toLowerCase())
  })
  const groups = groupClinicalRows(filtered, consultations, 'date')
  if (!records.length) return <div className="empty-state">No medical records are recorded.</div>
  return <div className="clinical-table-view">
    <div className="clinical-table-toolbar">
      <label className="clinical-table-search"><span>Search records</span><input value={query} onChange={event => setQuery(event.target.value)} placeholder="Search clinical details, source or consultation" /></label>
      <label className="clinical-table-filter"><span>Record type</span><select value={recordType} onChange={event => setRecordType(event.target.value)}><option value="">All record types</option>{types.map(type => <option key={type} value={type}>{type}</option>)}</select></label>
      <span className="clinical-result-count">{filtered.length} of {records.length} records</span>
    </div>
    {groups.length ? groups.map(group => <details className="clinical-table-group" key={group.key}>
      <summary><span><strong>{group.title}</strong><small>{group.consultation ? `${group.consultation.department} · ${group.consultation.doctor || 'Doctor not recorded'} · Consultation #${group.consultation.id}` : 'Historical records not linked to a consultation'}</small></span><b>{group.items.length} record{group.items.length === 1 ? '' : 's'}</b></summary>
      <div className="clinical-table-scroll"><table className="clinical-data-table medical-records-table">
        <thead><tr><th>Record Type</th><th>Clinical Details</th><th>Date</th><th>Source / Consultation</th><th>Status</th><th>Actions</th></tr></thead>
        <tbody>{group.items.map((record: any) => {
          const canManage = ['doctor', 'admin'].includes(auth.user.role)
          const consultationUrl = record.consultation_id == null ? '' : `/hospital/patients/${encodeURIComponent(patientId)}?tab=consultations&consultation=${encodeURIComponent(String(record.consultation_id))}`
          return <tr key={record.id}>
            <td><span className="record-type-label">{record.record_type || 'Other'}</span>{record.title && record.title !== record.record_type && <small>{record.title}</small>}</td>
            <td><ExpandableClinicalText text={record.details || ''} /></td>
            <td>{formatConsultationDate(record.date)}</td>
            <td><span>{record.source || 'Source not recorded'}</span><small>{record.author || 'Doctor not recorded'} · Record #{record.id}</small>{record.consultation_id != null && <NavLink className="clinical-table-link" to={consultationUrl}>Consultation #{record.consultation_id}</NavLink>}</td>
            <td><span className={`clinical-state ${record.archived_at ? 'archived' : 'confirmed'}`}>{record.archived_at ? 'Archived' : 'Confirmed'}</span></td>
            <td><div className="clinical-table-actions">{record.consultation_id != null && <NavLink className="clinical-row-action" to={consultationUrl}>View visit</NavLink>}{canManage && <ArchiveButton resource="records" recordId={record.id} archived={Boolean(record.archived_at)} token={auth.token} label="record" onComplete={onSaved} />}</div></td>
          </tr>
        })}</tbody>
      </table></div>
    </details>) : <div className="empty-state clinical-filter-empty">No records match the selected search and type filters.</div>}
  </div>
}

function ExpandableClinicalText({ text }: { text: string }) {
  const cleanText = text.trim()
  if (cleanText.length <= 180) return <span className="clinical-detail-text">{cleanText || 'Not recorded'}</span>
  return <details className="clinical-detail-expand"><summary>{cleanText.slice(0, 180)}... <span>Read full details</span></summary><p>{cleanText}</p></details>
}

function PrescriptionsTable({ prescriptions, consultations, patientId, auth, onSaved }: { prescriptions: any[]; consultations: any[]; patientId: string; auth: NonNullable<TokenState>; onSaved: () => void | Promise<void> }) {
  const [query, setQuery] = useState('')
  const filtered = prescriptions.filter(prescription =>
    [prescription.medication, prescription.dosage, prescription.frequency, prescription.duration, prescription.instructions, prescription.author, prescription.source, prescription.consultation_id, prescription.issued_at]
      .join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  const groups = groupClinicalRows(filtered, consultations, 'issued_at')
  if (!prescriptions.length) return <div className="empty-state">No prescriptions are recorded.</div>
  return <div className="clinical-table-view">
    <div className="clinical-table-toolbar">
      <label className="clinical-table-search"><span>Search prescriptions</span><input value={query} onChange={event => setQuery(event.target.value)} placeholder="Search medicine, dosage, doctor or consultation" /></label>
      <span className="clinical-result-count">{filtered.length} of {prescriptions.length} prescriptions</span>
    </div>
    {groups.length ? groups.map(group => <details className="clinical-table-group" key={group.key}>
      <summary><span><strong>{group.title}</strong><small>{group.consultation ? `${group.consultation.department} · ${group.consultation.doctor || 'Doctor not recorded'} · Consultation #${group.consultation.id}` : 'Historical prescriptions not linked to a consultation'}</small></span><b>{group.items.length} prescription{group.items.length === 1 ? '' : 's'}</b></summary>
      <div className="clinical-table-scroll"><table className="clinical-data-table prescriptions-table">
        <thead><tr><th>Medicine</th><th>Strength</th><th>Dosage</th><th>Route</th><th>Frequency</th><th>Duration</th><th>Quantity</th><th>Instructions</th><th>Issued / Doctor</th><th>Prescribing Consultation</th><th>Status</th><th>Actions</th></tr></thead>
        <tbody>{group.items.map((prescription: any) => <PrescriptionTableRow key={prescription.id} prescription={prescription} patientId={patientId} auth={auth} onSaved={onSaved} />)}</tbody>
      </table></div>
    </details>) : <div className="empty-state clinical-filter-empty">No prescriptions match the search.</div>}
  </div>
}

function PrescriptionTableRow({ prescription, patientId, auth, onSaved }: { prescription: any; patientId: string; auth: NonNullable<TokenState>; onSaved: () => void | Promise<void> }) {
  const [expanded, setExpanded] = useState(false)
  const canManage = ['doctor', 'admin'].includes(auth.user.role)
  const consultationUrl = prescription.consultation_id == null ? '' : `/hospital/patients/${encodeURIComponent(patientId)}?tab=consultations&consultation=${encodeURIComponent(String(prescription.consultation_id))}`
  const recordValue = (value: any) => String(value || '').trim() || 'Not recorded'
  return <>
    <tr>
      <td><strong className="medicine-name">{prescription.medication || 'Medicine not recorded'}</strong><small>Prescription #{prescription.id}</small></td>
      <td>{recordValue(prescription.strength)}</td>
      <td className="medication-dosage">{recordValue(prescription.dosage)}</td>
      <td>{recordValue(prescription.route)}</td>
      <td>{recordValue(prescription.frequency)}</td>
      <td>{recordValue(prescription.duration)}</td>
      <td>{recordValue(prescription.quantity)}</td>
      <td>{prescription.instructions ? <ExpandableClinicalText text={prescription.instructions} /> : <span className="clinical-value-missing">Not recorded</span>}</td>
      <td>{formatConsultationDate(prescription.issued_at)}<small>{prescription.author || 'Doctor not recorded'}</small></td>
      <td>{prescription.consultation_id != null ? <NavLink className="clinical-table-link" to={consultationUrl}>Consultation #{prescription.consultation_id}</NavLink> : <span className="clinical-value-missing">Not linked</span>}</td>
      <td><span className={`clinical-state ${prescription.archived_at ? 'archived' : 'confirmed'}`}>{prescription.archived_at ? 'Archived' : 'Recorded'}</span></td>
      <td><div className="clinical-table-actions"><button className="clinical-row-action" type="button" onClick={() => setExpanded(value => !value)}>{expanded ? 'Hide' : 'View'}</button>{canManage && <ArchiveButton resource="prescriptions" recordId={prescription.id} archived={Boolean(prescription.archived_at)} token={auth.token} label="prescription" onComplete={onSaved} />}</div></td>
    </tr>
    {expanded && <tr className="prescription-expanded-row"><td colSpan={12}><div className="prescription-expanded-content">
      <div><b>Medicine</b><span>{prescription.medication || 'Not recorded'}</span></div>
      <div><b>Dosage</b><span>{recordValue(prescription.dosage)}</span></div>
      <div><b>Route</b><span>{recordValue(prescription.route)}</span></div>
      <div><b>Frequency and duration</b><span>{[prescription.frequency, prescription.duration].filter(Boolean).join(' · ') || 'Not recorded'}</span></div>
      <div><b>Quantity</b><span>{recordValue(prescription.quantity)}</span></div>
      <div><b>Instructions</b><span>{recordValue(prescription.instructions)}</span></div>
      <div><b>Prescribed by</b><span>{prescription.author || 'Doctor not recorded'} · {prescription.source || 'Source not recorded'}</span></div>
      <div><b>Issued</b><span>{prescription.issued_at || 'Date not recorded'} · Prescription #{prescription.id}</span></div>
    </div></td></tr>}
  </>
}

function ConsultationCard({ consultation, auth, canEdit, highlighted, onSaved }: { consultation: any; auth: NonNullable<TokenState>; canEdit: boolean; highlighted: boolean; onSaved: () => void | Promise<void> }) {
  const [editing, setEditing] = useState(false)
  const extraction = consultation.ai_extraction || {}
  const review = consultation.extraction_review || {}
  const sectionDecisions = review.section_decisions || {}
  const structuredSections: Array<[string, string]> = [
    ['presenting_complaints', 'Presenting Complaint'], ['symptoms', 'Symptoms'],
    ['clinical_findings', 'Clinical Findings'], ['diagnoses', 'Diagnosis'],
    ['treatments', 'Treatment'], ['prescriptions', 'Prescriptions'],
    ['allergies', 'Allergies'], ['instructions', 'Doctor Instructions'],
    ['follow_up_recommendations', 'Follow-up'],
  ]
  const formatValues = (values: any[]) => values.map(value => typeof value === 'string'
    ? value
    : [value.medication, value.dosage, value.frequency, value.duration, value.instructions].filter(Boolean).join(' · '))
  const recordGroups = new Map<string, any[]>()
  for (const record of consultation.records || []) {
    const recordType = record.record_type || 'Clinical record'
    recordGroups.set(recordType, [...(recordGroups.get(recordType) || []), record])
  }
  const recordTypeOrder = ['Presenting complaint', 'Symptom', 'Clinical finding', 'Diagnosis', 'Treatment', 'Allergy', 'Doctor-approved instruction', 'Follow-up recommendation']
  const sortedRecordGroups = [...recordGroups.entries()].sort(([left], [right]) => {
    const leftIndex = recordTypeOrder.indexOf(left)
    const rightIndex = recordTypeOrder.indexOf(right)
    return (leftIndex < 0 ? recordTypeOrder.length : leftIndex) - (rightIndex < 0 ? recordTypeOrder.length : rightIndex) || left.localeCompare(right)
  })
  const consultationTitle = consultation.reason || consultation.diagnosis || consultation.summary || 'OP consultation'
  return <article className={`consultation-card${highlighted ? ' highlighted' : ''}`} id={`consultation-${consultation.id}`}>
    <details className="consultation-accordion" open={highlighted || undefined}>
      <summary><div className="consultation-summary-main"><strong>{formatConsultationDate(consultation.date)} - {consultationTitle}</strong><span>{consultation.department} · {consultation.doctor || 'Doctor not recorded'} · {consultation.ai_extraction ? 'Approved' : 'Recorded'} · OP ID {consultation.op_id}</span></div><span className="consultation-summary-counts">{consultation.records?.length ?? 0} records · {consultation.prescriptions?.length ?? 0} prescriptions</span></summary>
      <div className="consultation-accordion-content">
        {editing ? <ConsultationEditor consultation={consultation} auth={auth} onCancel={() => setEditing(false)} onSaved={async () => { setEditing(false); await onSaved() }} /> : <>
          <div className="consultation-detail-toolbar">
            {consultation.archived_at && <span className="archive-label">Archived {consultation.archived_at}</span>}
            <span>{consultation.doctor || 'Doctor not recorded'} · OP ID {consultation.op_id}</span>
            {canEdit && <div className="row-actions">{!consultation.archived_at && <button className="secondary" type="button" onClick={() => setEditing(true)}>Edit consultation</button>}<ArchiveButton resource="consultations" recordId={consultation.id} archived={Boolean(consultation.archived_at)} token={auth.token} label="consultation" onComplete={onSaved} /></div>}
          </div>
          <section className="consultation-detail-section"><h4>Original doctor notes</h4><p>{consultation.clinical_notes || 'No original notes saved.'}</p></section>
          <section className="consultation-detail-section"><h4>AI-extracted draft and review outcome</h4>
            {Object.keys(extraction).length ? <div className="approved-extraction-grid">{structuredSections.map(([key, title]) => {
              const items = formatValues(extraction[key] || [])
              const decision = sectionDecisions[key] || (items.length ? 'approved' : 'no information recorded')
              return <div key={key}><b>{title}</b><span className={`review-outcome ${decision}`}>{decision === 'approved' ? 'Approved' : decision === 'rejected' ? 'Rejected' : decision}</span><p>{items.length ? items.join('; ') : 'None recorded'}</p></div>
            })}</div> : <p>No AI extraction was linked to this consultation.</p>}
          </section>
          <section className="consultation-detail-section"><h4>Doctor-approved clinical records</h4>
            {sortedRecordGroups.length ? <div className="approved-record-groups">{sortedRecordGroups.map(([recordType, groupRecords]) => <div className="approved-record-group" key={recordType}><h5>{recordType} <span>{groupRecords.length}</span></h5>{groupRecords.map((record: any) => <p className="approved-clinical-item" key={record.id}><span>{record.details}</span><small>{record.date} · {record.source || 'Doctor-approved consultation extraction'} · Consultation {consultation.id}</small></p>)}</div>)}</div> : <p>No linked medical records.</p>}
          </section>
          <section className="consultation-detail-section"><h4>Doctor-approved prescriptions</h4>
            {consultation.prescriptions?.length ? consultation.prescriptions.map((prescription: any) => <p className="approved-clinical-item" key={prescription.id}><b>{prescription.medication}</b><span>{[prescription.dosage, prescription.frequency, prescription.duration, prescription.instructions].filter(Boolean).join(' · ')}</span><small>{prescription.issued_at || consultation.date} · {prescription.source || 'Doctor-approved consultation extraction'} · Consultation {consultation.id}</small></p>) : <p>No linked prescriptions.</p>}
          </section>
          {consultation.instructions && !consultation.records?.some((record: any) => record.record_type === 'Doctor-approved instruction') && <section className="consultation-detail-section"><h4>Doctor instructions</h4><p>{consultation.instructions}</p></section>}
          {consultation.follow_up_recommendations && <section className="consultation-detail-section"><h4>Follow-up</h4><p>{consultation.follow_up_recommendations}</p></section>}
        </>}
      </div>
    </details>
  </article>
}

function PatientChatHistory({ tickets, auth, onSaved }: { tickets: any[]; auth: NonNullable<TokenState>; onSaved: () => void | Promise<void> }) {
  const rows = tickets.filter(ticket => ticket.source === 'PATIENT CHAT')
  return <section className="patient-section">
    <div className="section-toolbar"><div><h2>Patient Chats</h2><p>Direct patient-to-doctor messages, separate from AI-handled phone calls.</p></div></div>
    {rows.length ? <div className="clinical-list">{rows.map(ticket => <article className="panel communication-card" key={ticket.id}>
      <header className="clinical-card-head"><div>{ticket.archived_at && <span className="archive-label">Archived {ticket.archived_at}</span>}<span className={`priority ${ticket.priority === 'Critical' ? 'critical' : ''}`}>{ticket.priority}</span><h3>{ticket.reason}</h3><small>{ticket.created} · {ticket.status}</small></div><div className="row-actions"><NavLink className="secondary" to={`/hospital/tickets/${encodeURIComponent(ticket.id)}${ticket.archived_at ? '?include_archived=true' : ''}`}>Open chat</NavLink>{['doctor', 'admin'].includes(auth.user.role) && <ArchiveButton resource="tickets" recordId={ticket.id} archived={Boolean(ticket.archived_at)} token={auth.token} label="chat" onComplete={onSaved} />}</div></header>
      <p className="communication-summary">{ticket.question}</p><MessageThread messages={ticket.messages ?? []} auth={auth} onSaved={onSaved} />
    </article>)}</div> : <div className="empty-state">No patient chat history is recorded.</div>}
  </section>
}

function MessageThread({ messages, auth, onSaved }: { messages: any[]; auth?: NonNullable<TokenState>; onSaved?: () => void | Promise<void> }) {
  return <div className="communication-thread">{messages.map(message => <ChatMessage key={message.id} message={message} auth={auth} onSaved={onSaved} />)}</div>
}

function TicketThreadMessage({ message, editable, auth, onSaved }: { message: any; editable: boolean; auth: NonNullable<TokenState>; onSaved: () => void | Promise<void> }) {
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState(message.text)
  const [error, setError] = useState('')
  const canEdit = editable && ['doctor', 'admin'].includes(auth.user.role) && !['Patient', 'AIERA'].includes(message.speaker) && !message.archived_at && Number.isInteger(message.id)
  const canRestore = editable && ['doctor', 'admin'].includes(auth.user.role) && message.archived_at && Number.isInteger(message.id)
  const save = async (event: FormEvent) => {
    event.preventDefault()
    try {
      await api(`/messages/${encodeURIComponent(message.id)}`, auth.token, { method: 'PATCH', body: JSON.stringify({ text: text.trim() }) })
      setEditing(false)
      await onSaved()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Care-team reply could not be updated.')
    }
  }
  return <div className={`escalation-message ${message.speaker === 'Patient' ? 'patient' : message.speaker === 'AIERA' ? 'assistant' : 'care-team'}`}>
    <div className="message-meta"><b>{message.speaker}</b><span>{message.timestamp}</span></div>
    {message.archived_at && <small className="archive-label">Archived {message.archived_at}</small>}
    {editing ? <form onSubmit={save}><textarea value={text} onChange={event => setText(event.target.value)} maxLength={2000} required /><div className="row-actions"><button className="secondary" type="button" onClick={() => setEditing(false)}>Cancel</button><button className="primary" type="submit">Save reply</button></div></form> : <p>{message.text}</p>}
    {canEdit && !editing && <div className="row-actions"><button className="secondary" type="button" onClick={() => { setText(message.text); setEditing(true) }}>Edit reply</button><ArchiveButton resource="messages" recordId={message.id} archived={false} token={auth.token} label="reply" onComplete={onSaved} /></div>}
    {canRestore && <ArchiveButton resource="messages" recordId={message.id} archived={Boolean(message.archived_at)} label="reply" token={auth.token} onComplete={onSaved} />}
    {error && <p className="form-error" role="alert">{error}</p>}
  </div>
}

function ChatMessage({ message, auth, onSaved }: { message: any; auth?: NonNullable<TokenState>; onSaved?: () => void | Promise<void> }) {
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState(message.text)
  const [error, setError] = useState('')
  const canEdit = Boolean(auth && ['doctor', 'admin'].includes(auth.user.role) && !['Patient', 'AIERA'].includes(message.speaker) && !message.archived_at)
  const save = async (event: FormEvent) => {
    event.preventDefault()
    if (!auth) return
    try {
      await api(`/messages/${encodeURIComponent(message.id)}`, auth.token, { method: 'PATCH', body: JSON.stringify({ text: text.trim() }) })
      setEditing(false)
      await onSaved?.()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Care-team reply could not be updated.')
    }
  }
  return <div className="communication-message">
    <b>{message.speaker}</b><span>{message.timestamp}</span>
    {message.archived_at && <small className="archive-label">Archived {message.archived_at}</small>}
    {editing ? <form onSubmit={save}><textarea value={text} onChange={event => setText(event.target.value)} maxLength={2000} required /><div className="row-actions"><button className="secondary" type="button" onClick={() => setEditing(false)}>Cancel</button><button className="primary" type="submit">Save reply</button></div>{error && <p className="form-error" role="alert">{error}</p>}</form> : <p>{message.text}</p>}
    {auth && !editing && canEdit && <div className="row-actions"><button className="secondary" type="button" onClick={() => { setText(message.text); setEditing(true) }}>Edit reply</button><ArchiveButton resource="messages" recordId={message.id} archived={Boolean(message.archived_at)} token={auth.token} label="reply" onComplete={onSaved || (() => Promise.resolve())} /></div>}
    {auth && message.archived_at && ['doctor', 'admin'].includes(auth.user.role) && <ArchiveButton resource="messages" recordId={message.id} archived={Boolean(message.archived_at)} token={auth.token} label="reply" onComplete={onSaved || (() => Promise.resolve())} />}
  </div>
}

function responseBubble(escalation: any): TranscriptMessage | null {
  return escalation?.doctor_response?.trim()
    ? { id: `response-${escalation.id}`, speaker: escalation.response_by || 'Care team', text: escalation.doctor_response, timestamp: escalation.response_at, kind: 'response' }
    : null
}

function PhoneConversationHistory({ conversations, tickets, auth, onSaved }: { conversations: any[]; tickets: any[]; auth: NonNullable<TokenState>; onSaved: () => void | Promise<void> }) {
  const [filter, setFilter] = useState<PhoneFilter>('unresolved')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [bulkBusy, setBulkBusy] = useState(false)
  const [bulkMessage, setBulkMessage] = useState('')
  const canDelete = ['doctor', 'admin'].includes(auth.user.role)
  const phoneCalls = conversations.filter(conversation => /phone|call/i.test(conversation.channel || ''))
  const entries = phoneCalls.map(conversation => {
    const escalation = tickets.find(ticket => ticket.conversation_id === conversation.id && ticket.source === 'PHONE CALL')
    return { conversation, escalation, needsAttention: phoneCallNeedsAttention(conversation, escalation) }
  })
  const unresolvedCount = entries.filter(entry => entry.needsAttention).length
  const visible = entries.filter(entry => matchesPhoneFilter(entry.needsAttention, filter))
  const visibleIds = visible.map(entry => String(entry.conversation.id))
  const selectedVisible = visibleIds.filter(id => selected.has(id))
  const allSelected = visibleIds.length > 0 && selectedVisible.length === visibleIds.length
  const changeFilter = (next: PhoneFilter) => { setFilter(next); setSelected(new Set()); setBulkMessage('') }
  const toggleOne = (id: string) => setSelected(current => {
    const next = new Set(current)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    return next
  })
  const toggleAll = () => setSelected(allSelected ? new Set() : new Set(visibleIds))
  const deleteSelected = async () => {
    const ids = selectedVisible
    if (!ids.length) return
    if (!window.confirm(`Move ${ids.length} phone conversation${ids.length === 1 ? '' : 's'} to Trash? Linked escalations are moved too, and everything can be restored from Trash.`)) return
    setBulkBusy(true)
    setBulkMessage('')
    const failed: string[] = []
    for (const id of ids) {
      try {
        await api(`/trash/conversations/${encodeURIComponent(id)}`, auth.token, { method: 'DELETE' })
      } catch {
        failed.push(id)
      }
    }
    setSelected(new Set(failed))
    setBulkBusy(false)
    setBulkMessage(failed.length
      ? `${ids.length - failed.length} moved to Trash; ${failed.length} could not be deleted and are still selected.`
      : `${ids.length} phone conversation${ids.length === 1 ? '' : 's'} moved to Trash.`)
    await onSaved()
  }
  return <section className="patient-section">
    <div className="section-toolbar phone-history-toolbar">
      <div><h2>Phone Conversations</h2><p>AIERA-handled call transcripts and their doctor-review escalations.</p></div>
      <label className="phone-filter">
        <span>Show</span>
        <select value={filter} onChange={event => changeFilter(event.target.value as PhoneFilter)} aria-label="Filter phone conversations">
          <option value="unresolved">Unresolved ({unresolvedCount})</option>
          <option value="resolved">Resolved ({entries.length - unresolvedCount})</option>
          <option value="all">All conversations ({entries.length})</option>
        </select>
      </label>
    </div>
    {canDelete && visible.length > 0 && <div className="phone-bulk-bar" role="toolbar" aria-label="Select phone conversations">
      <label className="phone-bulk-all"><input type="checkbox" checked={allSelected} onChange={toggleAll} disabled={bulkBusy} aria-label="Select all shown phone conversations" /> Select all ({visible.length})</label>
      <span className="phone-bulk-count" aria-live="polite">{selectedVisible.length ? `${selectedVisible.length} selected` : 'None selected'}</span>
      <button type="button" className="secondary trash-action" disabled={!selectedVisible.length || bulkBusy} onClick={() => void deleteSelected()}>{bulkBusy ? 'Moving to Trash…' : `Delete selected${selectedVisible.length ? ` (${selectedVisible.length})` : ''}`}</button>
    </div>}
    {bulkMessage && <p className="esc-notice" role="status">{bulkMessage}</p>}
    {visible.length ? <div className="clinical-list">{visible.map(({ conversation, escalation, needsAttention }) => {
      const status = escalation ? escalation.status : conversation.status
      const messages: TranscriptMessage[] = (conversation.messages ?? []).map((message: any) => ({ id: message.id, speaker: message.speaker, text: message.text, timestamp: message.timestamp }))
      const reply = responseBubble(escalation)
      if (reply) messages.push(reply)
      return <article className="panel communication-card phone-call-card" key={conversation.id}>
        <header className="phone-call-head">
          <div className="phone-call-title">
            {canDelete && <input type="checkbox" className="phone-select-box" checked={selected.has(String(conversation.id))} onChange={() => toggleOne(String(conversation.id))} disabled={bulkBusy} aria-label={`Select phone conversation from ${conversation.start_time}`} />}
            {conversation.archived_at && <span className="archive-label">Archived {conversation.archived_at}</span>}
            <span className={`esc-status esc-status-${needsAttention ? 'open' : 'done'}`}>{status}</span>
            <small>{conversation.start_time} · {conversation.duration} · {conversation.agent}</small>
          </div>
          <div className="phone-call-actions">
            {escalation && <TicketStatusSelect ticket={escalation} token={auth.token} onChanged={() => { void onSaved() }} />}
            {escalation && <NavLink className="secondary esc-review-link" to={`/hospital/tickets/${encodeURIComponent(escalation.id)}${escalation.archived_at ? '?include_archived=true' : ''}`}>Review</NavLink>}
            {['doctor', 'admin'].includes(auth.user.role) && <ArchiveButton resource="conversations" recordId={conversation.id} archived={Boolean(conversation.archived_at)} token={auth.token} label="phone conversation" onComplete={onSaved} />}
          </div>
        </header>
        <ChatTranscript messages={messages} initialVisible={4} maxHeight="340px" />
        {escalation && <div className="phone-call-foot"><ResponseDelivery ticket={escalation} /></div>}
      </article>
    })}</div> : <div className="empty-state phone-empty">{entries.length
      ? `No ${filter === 'unresolved' ? 'unresolved' : 'resolved'} phone conversations. Use the filter to see ${filter === 'unresolved' ? 'resolved' : 'unresolved'} or all conversations.`
      : 'No phone conversations are recorded.'}</div>}
  </section>
}

function FollowUpEditor({ patientId, auth, onCancel, onSaved }: { patientId: string; auth: NonNullable<TokenState>; onCancel: () => void; onSaved: () => void | Promise<void> }) {
  const [instruction, setInstruction] = useState('')
  const [scheduled, setScheduled] = useState(new Date().toISOString().slice(0, 10))
  const [channel, setChannel] = useState('Patient portal')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const save = async (event: FormEvent) => {
    event.preventDefault()
    setSaving(true)
    setError('')
    try {
      await api(`/patients/${encodeURIComponent(patientId)}/followups`, auth.token, { method: 'POST', body: JSON.stringify({ instruction: instruction.trim(), scheduled, channel }) })
      await onSaved()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Follow-up could not be scheduled.')
    } finally {
      setSaving(false)
    }
  }
  return <form className="panel clinical-editor" onSubmit={save}>
    <h3>Schedule a doctor-approved follow-up</h3>
    <label>Approved instruction<textarea value={instruction} onChange={event => setInstruction(event.target.value)} maxLength={2000} rows={3} required /></label>
    <label>Scheduled date<input type="date" value={scheduled} onChange={event => setScheduled(event.target.value)} required /></label>
    <label>Reminder channel<select value={channel} onChange={event => setChannel(event.target.value)}><option>Patient portal</option><option>Phone</option><option>SMS</option></select></label>
    {error && <p className="form-error" role="alert">{error}</p>}
    <div className="record-editor-actions"><button className="secondary" type="button" disabled={saving} onClick={onCancel}>Cancel</button><button className="primary" type="submit" disabled={saving}>{saving ? 'Scheduling...' : 'Schedule follow-up'}</button></div>
  </form>
}

function FollowUpCard({ followup, auth, onSaved }: { followup: any; auth: NonNullable<TokenState>; onSaved: () => void | Promise<void> }) {
  const [error, setError] = useState('')
  const [editing, setEditing] = useState(false)
  const [instruction, setInstruction] = useState(followup.instruction)
  const [scheduled, setScheduled] = useState(followup.scheduled)
  const [channel, setChannel] = useState(followup.channel)
  const canEdit = ['doctor', 'admin'].includes(auth.user.role)
  const update = async (patch: any) => {
    try {
      await api(`/followups/${encodeURIComponent(followup.id)}`, auth.token, { method: 'PATCH', body: JSON.stringify(patch) })
      await onSaved()
      return true
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Follow-up could not be updated.')
      return false
    }
  }
  const save = async (event: FormEvent) => {
    event.preventDefault()
    if (await update({ instruction: instruction.trim(), scheduled, channel })) setEditing(false)
  }
  return <article className="panel followup-card">
    <div>{followup.archived_at && <span className="archive-label">Archived {followup.archived_at}</span>}
      {editing ? <form className="record-editor" onSubmit={save}><label>Approved instruction<textarea value={instruction} onChange={event => setInstruction(event.target.value)} maxLength={2000} rows={2} required /></label><label>Scheduled date<input type="date" value={scheduled.slice(0, 10)} onChange={event => setScheduled(event.target.value)} required /></label><label>Reminder channel<select value={channel} onChange={event => setChannel(event.target.value)}><option>Patient portal</option><option>Phone</option><option>SMS</option></select></label><div className="row-actions"><button className="secondary" type="button" onClick={() => { setInstruction(followup.instruction); setScheduled(followup.scheduled); setChannel(followup.channel); setEditing(false) }}>Cancel</button><button className="primary" type="submit">Save follow-up</button></div></form> : <><span className="status neutral">{followup.scheduled}</span><h3>{followup.instruction}</h3><p>Approved by {followup.approved_by} · {followup.channel}</p></>}
    </div>
    {!followup.archived_at && <label>Completion<select value={followup.completion} onChange={event => update({ completion: event.target.value })}><option>Pending</option><option>Completed</option><option>Missed</option></select></label>}
    {canEdit && <div className="row-actions">{!followup.archived_at && <button className="secondary" type="button" onClick={() => { if (!editing) { setInstruction(followup.instruction); setScheduled(followup.scheduled); setChannel(followup.channel) } setEditing(value => !value) }}>Edit follow-up</button>}<ArchiveButton resource="followups" recordId={followup.id} archived={Boolean(followup.archived_at)} token={auth.token} label="follow-up" onComplete={onSaved} /></div>}
    {error && <p className="form-error" role="alert">{error}</p>}
  </article>
}

function ConversationProfileRedirect({ auth }: { auth: NonNullable<TokenState> }) {
  const { id } = useParams()
  const navigate = useNavigate()
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    if (!id) return
    api(`/conversations/${encodeURIComponent(id)}`, auth.token)
      .then(result => {
        if (!active) return
        const tab = /chat/i.test(result.conversation.channel || '') ? 'chats' : 'phone-conversations'
        navigate(`/hospital/patients/${encodeURIComponent(result.conversation.patient_id)}?tab=${tab}`, { replace: true })
      })
      .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Conversation could not be opened.') })
    return () => { active = false }
  }, [auth.token, id, navigate])
  return <div className="loading" role={error ? 'alert' : undefined}>{error || 'Opening patient communication history...'}</div>
}

function PatientChats({ auth }: { auth: NonNullable<TokenState> }) {
  const [searchParams, setSearchParams] = useSearchParams()
  const [rows, setRows] = useState<any[]>([])
  const [status, setStatus] = useState('')
  const [priority, setPriority] = useState('')
  const [error, setError] = useState('')
  const showArchived = searchParams.get('archived') === '1'
  const load = () => api(`/tickets?include_archived=${showArchived}`, auth.token)
    .then(all => { setRows(all.filter((ticket: any) => ticket.source === 'PATIENT CHAT')); setError('') })
    .catch(reason => setError(reason instanceof Error ? reason.message : 'Patient chats could not be loaded.'))
  useEffect(() => { load() }, [auth.token, showArchived])
  const filtered = rows.filter(row =>
    (!status || row.status === status) &&
    (!priority || row.priority === priority)
  )
  const toggleArchived = () => {
    const next = new URLSearchParams(searchParams)
    if (showArchived) next.delete('archived')
    else next.set('archived', '1')
    setSearchParams(next, { replace: true })
  }
  return <Page title="Patient Chats" subtitle="Two-way asynchronous questions submitted through the patient portal"
    actions={<div className="page-head-actions"><button className="secondary" type="button" onClick={toggleArchived}>{showArchived ? 'Hide archived' : 'Show archived'}</button><button className="secondary" onClick={load}>Refresh</button></div>}>
    <div className="filters">
      <select className="secondary" value={status} onChange={event => setStatus(event.target.value)} aria-label="Filter patient chats by status">
        <option value="">All statuses</option>{['Open','Assigned','In Review','Awaiting Patient','Resolved','Closed','Reopened'].map(value => <option key={value}>{value}</option>)}
      </select>
      <select className="secondary" value={priority} onChange={event => setPriority(event.target.value)} aria-label="Filter patient chats by priority">
        <option value="">All priorities</option>{['Low','Medium','High','Critical'].map(value => <option key={value}>{value}</option>)}
      </select>
    </div>
    {error ? <div className="empty-state" role="alert">{error}</div>
      : <div className="ticket-grid">{filtered.map(ticket => <article className="panel ticket-card" key={ticket.id}>
        <div className="ticket-head"><b>{ticket.id}</b><div className="ticket-labels"><span className="call-origin">PATIENT CHAT</span><span className={`priority ${ticket.priority.toLowerCase() === 'critical' ? 'critical' : ''}`}>{ticket.priority}</span></div></div>
        {ticket.archived_at && <span className="archive-label">Archived {ticket.archived_at}</span>}
        <h3>{ticket.patient_name}</h3><p className="ticket-question">{ticket.question}</p><p>{ticket.reason}</p>
        <dl><dt>Patient / OP ID</dt><dd>{ticket.patient_id} · {ticket.op_id}</dd><dt>Updated</dt><dd>{ticket.created}</dd></dl>
        <div className="ticket-actions"><TicketStatusSelect ticket={ticket} token={auth.token} onChanged={() => { void load() }} /><NavLink className="primary" to={`/hospital/tickets/${encodeURIComponent(ticket.id)}${ticket.archived_at ? '?include_archived=true' : ''}`}><MessageSquare /> Open chat</NavLink>{['doctor', 'admin'].includes(auth.user.role) && <ArchiveButton resource="tickets" recordId={ticket.id} archived={Boolean(ticket.archived_at)} token={auth.token} label="chat" onComplete={load} />}</div>
      </article>)}{filtered.length === 0 && <div className="empty-state">No patient chat queries match these filters.</div>}</div>}
  </Page>
}

function Tickets({ auth }: { auth: NonNullable<TokenState> }) {
  const [searchParams, setSearchParams] = useSearchParams()
  const [rows, setRows] = useState<any[]>([])
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [bulkBusy, setBulkBusy] = useState('')
  const [bulkNotice, setBulkNotice] = useState('')
  const selectAllRef = useRef<HTMLInputElement | null>(null)
  const canManage = ['doctor', 'admin'].includes(auth.user.role)
  const showArchived = searchParams.get('archived') === '1'
  const load = () => {
    setLoading(true)
    return api(`/tickets?status=${encodeURIComponent(status)}&include_archived=${showArchived}`, auth.token)
      .then(all => { setRows(all.filter((ticket: any) => ticket.source === 'PHONE CALL')); setError('') })
      .catch(reason => setError(reason instanceof Error ? reason.message : 'Escalations could not be loaded.'))
      .finally(() => setLoading(false))
  }
  useEffect(() => { load() }, [auth.token, status, showArchived])
  // Keep callback badges live while any call is ringing or in progress.
  const anyCallbackActive = rows.some(row => row.callback?.active)
  useEffect(() => {
    if (!anyCallbackActive) return
    const timer = window.setInterval(() => {
      void api(`/tickets?status=${encodeURIComponent(status)}&include_archived=${showArchived}`, auth.token)
        .then(all => setRows(all.filter((ticket: any) => ticket.source === 'PHONE CALL')))
        .catch(() => undefined)
    }, 4000)
    return () => window.clearInterval(timer)
  }, [anyCallbackActive, auth.token, status, showArchived])
  const toggleArchived = () => {
    const next = new URLSearchParams(searchParams)
    if (showArchived) next.delete('archived')
    else next.set('archived', '1')
    setSearchParams(next, { replace: true })
    setSelected(new Set())
  }
  // Selection only ever holds cards that are still on screen (a filter change or reload can remove some).
  useEffect(() => {
    setSelected(current => {
      const visible = new Set(rows.map(row => row.id))
      const kept = new Set([...current].filter(id => visible.has(id)))
      return kept.size === current.size ? current : kept
    })
  }, [rows])
  const allSelected = rows.length > 0 && selected.size === rows.length
  useEffect(() => {
    if (selectAllRef.current) selectAllRef.current.indeterminate = selected.size > 0 && !allSelected
  }, [selected, allSelected])
  const toggleOne = (id: string) => setSelected(current => {
    const next = new Set(current)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    return next
  })
  const toggleAll = () => setSelected(allSelected ? new Set() : new Set(rows.map(row => row.id)))
  // Runs the same single-record action for every selected escalation and reports exactly what happened.
  const selectedRows = rows.filter(row => selected.has(row.id))
  // The archived view lists archived and active escalations together, so the button follows what is selected: restore
  // when everything selected is archived, otherwise archive (already-archived ones are left alone).
  const restoreMode = selectedRows.length > 0 && selectedRows.every(row => row.archived_at)
  const bulkAct = async (kind: 'archive' | 'restore' | 'trash') => {
    const ids = selectedRows
      .filter(row => kind === 'trash' || (kind === 'restore' ? row.archived_at : !row.archived_at))
      .map(row => row.id)
    if (!ids.length || bulkBusy) return
    const count = `${ids.length} phone escalation${ids.length === 1 ? '' : 's'}`
    const prompt = kind === 'trash'
      ? `Move ${count} to Trash? They can be restored later. Linked records may also be moved to Trash.`
      : kind === 'archive' ? `Archive ${count}? They can be restored later from archived items.` : `Restore ${count}?`
    if (!window.confirm(prompt)) return
    setBulkBusy(kind)
    setBulkNotice('')
    const outcomes = await Promise.allSettled(ids.map(id => api(
      kind === 'trash' ? `/trash/tickets/${encodeURIComponent(id)}` : `/archive/tickets/${encodeURIComponent(id)}`,
      auth.token,
      { method: kind === 'restore' ? 'PATCH' : 'DELETE' },
    )))
    const failed = outcomes.filter(outcome => outcome.status === 'rejected').length
    const done = ids.length - failed
    const verb = kind === 'trash' ? 'moved to Trash' : kind === 'archive' ? 'archived' : 'restored'
    setBulkNotice(failed
      ? `${done} ${verb}; ${failed} could not be changed. Refresh and try those again.`
      : `${done} phone escalation${done === 1 ? '' : 's'} ${verb}.`)
    setSelected(new Set())
    setBulkBusy('')
    await load()
  }
  // Update the card in place after an inline status change; with a status filter active the card
  // leaves the list once it no longer matches.
  const applyUpdate = (updated: any) => setRows(current => current
    .map(row => row.id === updated.id ? { ...row, ...updated } : row)
    .filter(row => !status || row.status === status))
  return <Page title="Phone escalations" subtitle="AIERA-handled phone queries requiring doctor review" actions={<div className="page-head-actions"><button className="secondary" type="button" onClick={toggleArchived}>{showArchived ? 'Hide archived' : 'Show archived'}</button><button className="secondary" onClick={load}>Refresh</button></div>}>
    <div className="filters"><button className={status === '' ? 'filter active' : 'filter'} onClick={() => setStatus('')}>All tickets</button>{['Open','Assigned','In Review','Awaiting Patient','Resolved','Closed','Reopened'].map(s => <button key={s} className={status === s ? 'filter active' : 'filter'} onClick={() => setStatus(s)}>{s}</button>)}</div>
    {canManage && rows.length > 0 && <div className="esc-bulkbar" role="toolbar" aria-label="Bulk actions for phone escalations">
      <label className="esc-select-all"><input ref={selectAllRef} type="checkbox" checked={allSelected} onChange={toggleAll} aria-label="Select all phone escalations" /> Select all ({rows.length})</label>
      <span className="esc-bulk-count" role="status">{selected.size ? `${selected.size} selected` : 'None selected'}</span>
      <div className="esc-bulk-actions">
        {selected.size > 0 && <button className="secondary" type="button" onClick={() => setSelected(new Set())} disabled={Boolean(bulkBusy)}>Clear</button>}
        <button className="secondary" type="button" disabled={!selected.size || Boolean(bulkBusy)} onClick={() => void bulkAct(restoreMode ? 'restore' : 'archive')}>
          {bulkBusy === 'archive' ? 'Archiving…' : bulkBusy === 'restore' ? 'Restoring…' : restoreMode ? 'Restore selected' : 'Archive selected'}
        </button>
        <button className="secondary trash-action" type="button" disabled={!selected.size || Boolean(bulkBusy)} onClick={() => void bulkAct('trash')} aria-label="Delete selected phone escalations (move to Trash)">
          {bulkBusy === 'trash' ? 'Moving…' : 'Delete selected'}
        </button>
      </div>
    </div>}
    {bulkNotice && <p className="esc-bulk-notice" role="status">{bulkNotice}</p>}
    {error ? <div className="empty-state" role="alert">{error}</div>
      : loading && !rows.length ? <div className="loading" role="status">Loading phone escalations…</div>
        : <div className="esc-grid">{rows.map(t => <article className={`panel esc-card ${selected.has(t.id) ? 'esc-selected' : ''}`} key={t.id} data-ticket-id={t.id}>
          <header className="esc-card-head">
            {canManage && <input className="esc-select" type="checkbox" checked={selected.has(t.id)} onChange={() => toggleOne(t.id)} aria-label={`Select phone escalation ${t.id}`} />}
            <div className="esc-card-id"><b>{t.id}</b><span className="call-origin">PHONE CALL</span><span className={`priority ${t.priority.toLowerCase() === 'critical' ? 'critical' : ''}`}>{t.priority}</span></div>
            <TicketStatusSelect ticket={t} token={auth.token} onChanged={applyUpdate} />
          </header>
          {t.archived_at && <span className="archive-label">Archived {t.archived_at}</span>}
          <h3 className="esc-patient">{t.patient_name}<small>{t.patient_id} · OP {t.op_id}</small></h3>
          <p className="esc-question">“{t.question}”</p>
          <p className="esc-reason">{t.reason}</p>
          <dl className="esc-meta">
            <div><dt>Consultation</dt><dd>{t.consultation_id != null ? <NavLink className="clinical-table-link" to={`/hospital/patients/${encodeURIComponent(t.patient_id)}?tab=consultations&consultation=${encodeURIComponent(t.consultation_id)}`}>#{t.consultation_id}</NavLink> : '—'}</dd></div>
            <div><dt>Department</dt><dd>{t.department}</dd></div>
            <div><dt>Assignee</dt><dd>{t.assignee || 'Unassigned'}</dd></div>
            <div><dt>Received</dt><dd>{t.created}</dd></div>
          </dl>
          <div className="esc-badges">
            <ResponseDelivery ticket={t} />
            {t.callback && <span className="esc-callback" title="Simulated callback to the patient's registered mobile">Callback <CallbackBadge status={t.callback.status} /></span>}
            {t.related_ticket_id && <span className="esc-related">Follow-up to {t.related_ticket_id}</span>}
          </div>
          <footer className="esc-actions">
            <NavLink className="primary esc-review" to={`/hospital/tickets/${encodeURIComponent(t.id)}${t.archived_at ? '?include_archived=true' : ''}`}>Review phone query</NavLink>
            {['doctor', 'admin'].includes(auth.user.role) && <ArchiveButton resource="tickets" recordId={t.id} archived={Boolean(t.archived_at)} token={auth.token} label="phone escalation" onComplete={load} />}
          </footer>
        </article>)}{rows.length === 0 && <div className="empty-state">{status ? `No phone escalations are ${status}.` : 'No phone escalations are recorded.'}</div>}</div>}
  </Page>
}

function TicketDetail({ auth }: { auth: NonNullable<TokenState> }) {
  const { id } = useParams()
  const [searchParams] = useSearchParams()
  const navigate = useNavigate()
  const includeArchived = searchParams.get('include_archived') === 'true'
  const [data, setData] = useState<any>(null)
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [saving, setSaving] = useState(false)
  const [editing, setEditing] = useState(false)
  const [metadata, setMetadata] = useState<any>(null)
  const canEdit = ['doctor', 'admin'].includes(auth.user.role)

  const load = () => {
    if (!id) return
    return api(`/tickets/${encodeURIComponent(id)}?include_archived=${includeArchived}`, auth.token)
      .then(result => { setData(result); setError(''); setMetadata({ reason: result.ticket.reason, department: result.ticket.department, assignee: result.ticket.assignee || '', priority: result.ticket.priority }) })
      .catch(reason => setError(reason instanceof Error ? reason.message : 'This escalation could not be loaded.'))
  }
  useEffect(() => { load() }, [auth.token, id, includeArchived])

  const sendResponse = async (event: FormEvent | null, resolve = false) => {
    event?.preventDefault()
    const text = draft.trim()
    if (!text) { setError('Write a response for the patient first.'); return }
    if (!id) return
    setSaving(true)
    setError('')
    setNotice('')
    try {
      await api(`/tickets/${encodeURIComponent(id)}/messages`, auth.token, {
        method: 'POST',
        body: JSON.stringify({ text, resolve }),
      })
      setDraft('')
      await load()
      setNotice(data?.ticket?.source === 'PHONE CALL'
        ? `Response saved${resolve ? ' and the request resolved' : ''}. A simulated callback to the patient's registered number has been started (no real call is placed); they can also read it in the Message AIERA portal.`
        : 'Reply sent to the patient chat.')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The response could not be sent.')
    } finally {
      setSaving(false)
    }
  }

  const saveMetadata = async (event: FormEvent) => {
    event.preventDefault()
    if (!id) return
    setSaving(true)
    setError('')
    try {
      await api(`/tickets/${encodeURIComponent(id)}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({ ...metadata, assignee: metadata.assignee.trim() || null }),
      })
      setEditing(false)
      await load()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Request details could not be updated.')
    } finally {
      setSaving(false)
    }
  }

  if (error && !data) return <div className="loading" role="alert">{error} <NavLink className="clinical-table-link" to="/hospital/tickets">Back to phone escalations</NavLink></div>
  if (!data) return <div className="loading" role="status">Loading escalation...</div>

  const { ticket } = data
  const isPhoneQuery = ticket.source === 'PHONE CALL'
  const thread = [...data.messages]
  if (!thread.some((message: any) => message.speaker === 'Patient' && message.text === ticket.question)) {
    thread.unshift({ id: `ticket-${ticket.id}`, speaker: 'Patient', text: ticket.question, timestamp: ticket.created })
  }
  if (ticket.source === 'PATIENT CHAT' && ticket.doctor_response && !thread.some((message: any) => message.text === ticket.doctor_response)) {
    thread.push({ id: `response-${ticket.id}`, speaker: 'Care team', text: ticket.doctor_response, timestamp: ticket.created })
  }
  const callMessages: TranscriptMessage[] = thread.map((message: any) => ({ id: message.id, speaker: message.speaker, text: message.text, timestamp: message.timestamp }))
  const reply = isPhoneQuery ? responseBubble(ticket) : null
  if (reply) callMessages.push(reply)

  return <Page title={isPhoneQuery ? `Phone query ${ticket.id}` : `Patient chat ${ticket.id}`} subtitle={`${ticket.patient_name} · ${ticket.patient_id} · OP ${ticket.op_id}`} actions={<div className="page-head-actions"><NavLink className="secondary" to={isPhoneQuery ? '/hospital/tickets' : '/hospital/chats'}><ArrowLeft /> Back to {isPhoneQuery ? 'phone escalations' : 'patient chats'}</NavLink>{canEdit && <ArchiveButton resource="tickets" recordId={ticket.id} archived={Boolean(ticket.archived_at)} token={auth.token} label={isPhoneQuery ? 'phone escalation' : 'chat'} onComplete={() => navigate(isPhoneQuery ? `/hospital/tickets${ticket.archived_at ? '' : '?archived=1'}` : `/hospital/chats${ticket.archived_at ? '' : '?archived=1'}`)} onTrashComplete={() => navigate('/hospital/trash')} />}</div>}>
    <div className="escalation-layout">
      <section className="panel escalation-chat">
        <div className="panel-head"><div><h3>{isPhoneQuery ? 'AIERA phone-call transcript' : 'Direct patient chat'}</h3><p>{isPhoneQuery ? 'The original call is never changed; your response is stored with it.' : 'Replies are delivered through the patient chat portal.'}</p></div><span className="call-origin">{isPhoneQuery ? 'PHONE CALL QUERY' : 'PATIENT CHAT'}</span></div>
        {isPhoneQuery
          ? <ChatTranscript messages={callMessages} initialVisible={10} maxHeight="50vh" empty="No call transcript was recorded for this request." />
          : <div className="escalation-thread" aria-live="polite">{thread.map((message: any) => <TicketThreadMessage key={message.id} message={message} editable={ticket.source === 'PATIENT CHAT'} auth={auth} onSaved={load} />)}</div>}
        {!ticket.archived_at && (isPhoneQuery
          ? <form className="esc-composer" onSubmit={event => sendResponse(event)}>
            <label htmlFor="doctor-response">{ticket.doctor_response ? 'Update your response to the patient' : 'Respond to the patient'}</label>
            <textarea id="doctor-response" value={draft} onChange={event => setDraft(event.target.value)} maxLength={2000} rows={3} placeholder="Write the response the patient will see in their portal and hear on their next call…" disabled={saving} />
            <div className="esc-composer-foot">
              <small>{draft.length}/2000 · Delivered by an automatic callback to the patient's registered number.</small>
              <div className="esc-composer-actions">
                <button className="secondary" type="button" disabled={!draft.trim() || saving} onClick={() => void sendResponse(null, true)}>Send &amp; resolve</button>
                <button className="primary" type="submit" disabled={!draft.trim() || saving}><Send /> {saving ? 'Sending…' : 'Send response'}</button>
              </div>
            </div>
          </form>
          : <form className="escalation-reply" onSubmit={event => sendResponse(event)}>
            <input value={draft} onChange={event => setDraft(event.target.value)} maxLength={2000} placeholder="Write a reply for the patient..." aria-label="Patient chat reply" />
            <button className="primary" type="submit" disabled={!draft.trim() || saving}><Send /> Send reply</button>
          </form>)}
        {notice && <p className="esc-notice" role="status">{notice}</p>}
        {error && <p className="form-error" role="alert">{error}</p>}
      </section>
      <aside className="panel escalation-context">
        <div className="panel-head"><h3>Request details</h3>{canEdit && !ticket.archived_at && <button className="secondary" type="button" onClick={() => { if (!editing) setMetadata({ reason: ticket.reason, department: ticket.department, assignee: ticket.assignee || '', priority: ticket.priority }); setEditing(value => !value) }}>{editing ? 'Cancel edit' : 'Edit details'}</button>}</div>
        {editing && metadata ? <form className="record-editor" onSubmit={saveMetadata}>
          <label>Reason<input value={metadata.reason} onChange={event => setMetadata((value: any) => ({ ...value, reason: event.target.value }))} maxLength={2000} required /></label>
          <label>Department<input value={metadata.department} onChange={event => setMetadata((value: any) => ({ ...value, department: event.target.value }))} maxLength={120} required /></label>
          <label>Assignee<input value={metadata.assignee} onChange={event => setMetadata((value: any) => ({ ...value, assignee: event.target.value }))} maxLength={120} /></label>
          <label>Priority<select value={metadata.priority} onChange={event => setMetadata((value: any) => ({ ...value, priority: event.target.value }))}>{['Low', 'Medium', 'High', 'Critical'].map(value => <option key={value}>{value}</option>)}</select></label>
          <button className="primary" type="submit" disabled={saving}>{saving ? 'Saving...' : 'Save details'}</button>
        </form> : <dl>
          <dt>Patient</dt><dd><NavLink className="clinical-table-link" to={`/hospital/patients/${encodeURIComponent(ticket.patient_id)}`}>{ticket.patient_name}</NavLink> · {ticket.patient_id}</dd>
          <dt>OP ID</dt><dd>{ticket.op_id}</dd>
          <dt>Original question</dt><dd className="esc-original-question">{ticket.question}</dd>
          {ticket.related_ticket_id && <><dt>Follow-up to</dt><dd><NavLink className="clinical-table-link" to={`/hospital/tickets/${encodeURIComponent(ticket.related_ticket_id)}`}>{ticket.related_ticket_id}</NavLink> (raised during a callback)</dd></>}
          <dt>Query type</dt><dd>{isPhoneQuery ? 'PHONE CALL QUERY' : 'PATIENT CHAT'}</dd>
          <dt>Reason</dt><dd>{ticket.reason}</dd>
          <dt>Department</dt><dd>{ticket.department}</dd>
          <dt>Received</dt><dd>{ticket.created}</dd>
          <dt>Channel</dt><dd>{ticket.channel || 'Unknown'}</dd>
          <dt>Assignee</dt><dd>{ticket.assignee || 'Unassigned'}</dd>
          {ticket.consultation_id != null && <><dt>Related consultation</dt><dd><NavLink className="clinical-table-link" to={`/hospital/patients/${encodeURIComponent(ticket.patient_id)}?tab=consultations&consultation=${encodeURIComponent(ticket.consultation_id)}`}>Open consultation #{ticket.consultation_id}</NavLink></dd></>}
        </dl>}
        <div className="ticket-status-picker esc-detail-status"><span>Request status</span>
          <TicketStatusSelect ticket={ticket} token={auth.token} onChanged={() => { void load() }} />
        </div>
        {isPhoneQuery && <div className="esc-detail-delivery"><span>Patient response</span><ResponseDelivery ticket={ticket} /></div>}
        <NavLink className="secondary profile-record-link" to={`/hospital/patients/${encodeURIComponent(ticket.patient_id)}?tab=records`}>Open authorized patient records</NavLink>
      </aside>
    </div>
    {isPhoneQuery && <CallbackPanel ticket={ticket} token={auth.token} canAct={['doctor', 'nurse', 'admin'].includes(auth.user.role)} onTicketChanged={() => { void load() }} />}
  </Page>
}

function FollowUps({ auth }: { auth: NonNullable<TokenState> }) {
  const [rows, setRows] = useState<any[]>([])
  const [showArchived, setShowArchived] = useState(false)
  const [error, setError] = useState('')
  const load = () => api(`/followups?include_archived=${showArchived}`, auth.token).then(rows => { setRows(rows); setError('') }).catch(reason => setError(reason instanceof Error ? reason.message : 'Follow-ups could not be loaded.'))
  useEffect(() => { load() }, [auth.token, showArchived])
  return <Page title="Follow-ups" subtitle="Doctor-approved reminders and completion status" actions={<div className="page-head-actions"><button className="secondary" type="button" onClick={() => setShowArchived(value => !value)}>{showArchived ? 'Hide archived' : 'Show archived'}</button><button className="primary" onClick={load}>Refresh</button></div>}>
    {error && <div className="empty-state" role="alert">{error}</div>}
    {rows.length ? <div className="clinical-list">{rows.map(f => <article className="panel followup-list-item" key={f.id}><NavLink to={`/hospital/patients/${encodeURIComponent(f.patient_id)}?tab=follow-ups`}>{f.patient_name} · {f.patient_id} · OP {f.op_id}</NavLink><FollowUpCard followup={f} auth={auth} onSaved={load} /></article>)}</div> : !error && <div className="empty-state">No follow-ups are scheduled.</div>}
  </Page>
}

function TrashPage({ auth }: { auth: NonNullable<TokenState> }) {
  const [items, setItems] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const load = async () => {
    setLoading(true)
    try {
      const result = await api('/trash', auth.token)
      setItems(result.items ?? [])
      setError('')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Trash could not be loaded.')
    } finally {
      setLoading(false)
    }
  }
  useEffect(() => { void load() }, [auth.token])
  const restore = async (item: any) => {
    try {
      await api(`/trash/${encodeURIComponent(item.resource)}/${encodeURIComponent(item.record_id)}`, auth.token, { method: 'PATCH' })
      await load()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The record could not be restored.')
    }
  }
  const resourceNames: Record<string, string> = {
    patients: 'Patient',
    consultations: 'Consultation',
    drafts: 'Consultation draft',
    records: 'Medical record',
    prescriptions: 'Prescription',
    followups: 'Follow-up',
    conversations: 'Phone/chat conversation',
    tickets: 'Chat/escalation',
    messages: 'Care-team reply',
  }
  return <Page title="Trash" subtitle="Deleted items are recoverable. Restoring a patient, consultation, or conversation also restores its linked items.">
    {error && <div className="form-error" role="alert">{error}</div>}
    {loading ? <div className="empty-state">Loading trash…</div>
      : items.length ? <div className="clinical-list trash-list">{items.map(item => <article className="panel trash-item" key={`${item.resource}:${item.record_id}`}>
        <div><span className="status neutral">{resourceNames[item.resource] || item.resource}</span><h3>{String(item.label || '').slice(0, 140)}</h3><p>{item.patient_name}{item.patient_id ? ` · ${item.patient_id}` : ''}</p><small>Moved to Trash {item.deleted_at}</small></div>
        <button className="secondary trash-restore" type="button" onClick={() => void restore(item)}>Restore</button>
      </article>)}</div> : <div className="empty-state">Trash is empty.</div>}
  </Page>
}

function Agents({ auth }: { auth: NonNullable<TokenState> }) {
  const [rows, setRows] = useState<any[]>([])
  useEffect(() => { api('/agent-logs', auth.token).then(setRows) }, [auth.token])
  const agents = ['Patient Support','Medical Record Retrieval','Safety and Triage','Doctor Coordination','Follow-up Agent']
  return <Page title="Agent activity" subtitle="Controlled multi-agent execution and operational outcomes" actions={<span className="status"><i className="live-dot" /> 5 agents available</span>}><div className="agent-grid">{agents.map((a,i)=><div className="agent-card" key={a}><div className="agent-icon"><Activity /></div><div><b>{a}</b><span>{i === 3 ? 'Available' : 'Idle'}</span></div><i className="live-dot" /></div>)}</div><div className="panel agent-table"><div className="panel-head"><h3>Recent execution history</h3><span>{rows.length} events</span></div><table><thead><tr><th>Time</th><th>Conversation</th><th>Agent</th><th>Event</th><th>Outcome</th><th>Duration</th></tr></thead><tbody>{rows.map(r => <tr key={r.id}><td>{r.timestamp}</td><td>{r.conversation_id}</td><td><b>{r.agent}</b></td><td>{r.event}</td><td>{r.outcome}</td><td>{r.duration_ms} ms</td></tr>)}</tbody></table></div></Page>
}

function SettingsPage({ auth }: { auth: NonNullable<TokenState> }) {
  const [audit, setAudit] = useState<any[]>([])
  useEffect(() => { api('/audit', auth.token).then(setAudit).catch(() => setAudit([])) }, [auth.token])
  return <Page title="Settings" subtitle="Hospital profile, integrations and access controls"><div className="settings-grid"><div className="panel settings-section"><h3>Hospital profile</h3><label>Hospital name<input defaultValue="AIERA Multispeciality Hospital" /></label><label>Primary location<input defaultValue="Bengaluru, Karnataka" /></label><label>Dedicated OP number<input defaultValue="+91 080 4400 1122" /></label></div><div className="panel settings-section"><h3>Voice integrations</h3><div className="integration"><b>Speech-to-text</b><span className="status neutral">Browser provider</span></div><div className="integration"><b>Text-to-speech</b><span className="status neutral">Browser provider</span></div><div className="integration"><b>Telephony</b><span className="status high">Simulated</span></div></div><div className="panel settings-section"><h3>Roles and permissions</h3>{['Administrator','Doctor','Nurse','OP Coordinator'].map(r => <div className="role-row" key={r}><ShieldCheck /><b>{r}</b><span>Configured</span></div>)}</div><div className="panel settings-section"><h3>Recent audit log</h3>{audit.length ? audit.slice(0,5).map(a => <div className="audit-row" key={a.id}><b>{a.actor}</b><span>{a.action}</span></div>) : <div className="empty-mini"><p>No administrator audit events available.</p></div>}</div></div></Page>
}

function ArchiveButton({ resource, recordId, archived, token, label, onComplete, onTrashComplete }: { resource: string; recordId: string | number; archived: boolean; token: string; label: string; onComplete: () => void | Promise<void>; onTrashComplete?: () => void | Promise<void> }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const act = async () => {
    if (!archived && !window.confirm(`Archive this ${label}? It can be restored later from archived items.`)) return
    setBusy(true)
    setError('')
    try {
      await api(`/archive/${encodeURIComponent(resource)}/${encodeURIComponent(String(recordId))}`, token, { method: archived ? 'PATCH' : 'DELETE' })
      await onComplete()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : `The ${label} could not be ${archived ? 'restored' : 'archived'}.`)
    } finally {
      setBusy(false)
    }
  }
  return <><span className="archive-action-wrap"><button className="secondary archive-action" type="button" disabled={busy} onClick={act}>{busy ? 'Saving...' : archived ? `Restore ${label}` : `Archive ${label}`}</button>{error && <span className="form-error archive-error" role="alert">{error}</span>}</span><TrashButton resource={resource} recordId={recordId} token={token} label={label} onComplete={onTrashComplete || onComplete} /></>
}

function TrashButton({ resource, recordId, token, label, onComplete }: { resource: string; recordId: string | number; token: string; label: string; onComplete: () => void | Promise<void> }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const act = async () => {
    const linkedWarning = resource === 'patients' || resource === 'consultations' || resource === 'tickets' || resource === 'conversations'
      ? ' Linked records may also be moved to Trash.'
      : ''
    if (!window.confirm(`Move this ${label} to Trash? It can be restored later.${linkedWarning}`)) return
    setBusy(true)
    setError('')
    try {
      await api(`/trash/${encodeURIComponent(resource)}/${encodeURIComponent(String(recordId))}`, token, { method: 'DELETE' })
      await onComplete()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : `The ${label} could not be moved to Trash.`)
    } finally {
      setBusy(false)
    }
  }
  return <span className="archive-action-wrap"><button className="secondary trash-action" type="button" title={`Move this ${label} to Trash; it can be restored later.`} aria-label={`Delete ${label} (move to Trash)`} disabled={busy} onClick={act}>{busy ? 'Moving…' : 'Delete'}</button>{error && <span className="form-error archive-error" role="alert">{error}</span>}</span>
}

export default function App() {
  const [auth, setAuth] = useState<TokenState>(() => {
    const raw = localStorage.getItem('aiera-auth')
    return raw ? JSON.parse(raw) : null
  })
  const login = (value: TokenState) => { setAuth(value); if (value) localStorage.setItem('aiera-auth', JSON.stringify(value)) }
  const logout = () => { setAuth(null); localStorage.removeItem('aiera-auth') }
  useEffect(() => {
    const handleExpiredSession = (event: Event) => {
      const expiredToken = (event as CustomEvent<string>).detail
      setAuth(current => {
        if (!current || current.token !== expiredToken) return current
        localStorage.removeItem('aiera-auth')
        return null
      })
    }
    window.addEventListener(SESSION_EXPIRED_EVENT, handleExpiredSession)
    return () => window.removeEventListener(SESSION_EXPIRED_EVENT, handleExpiredSession)
  }, [])
  return <BrowserRouter><Routes>
    <Route path="/patient/*" element={<PatientPortal />} />
    <Route path="/patient-chat" element={<PatientChatPortal />} />
    <Route path="/patient-callback" element={<PatientCallbackConsole />} />
    <Route path="/hospital/*" element={auth ? <Shell auth={auth} onLogout={logout} /> : <Login onLogin={login} />} />
    <Route path="*" element={<Navigate to="/hospital" replace />} />
  </Routes></BrowserRouter>
}
