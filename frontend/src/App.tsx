import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { BrowserRouter, NavLink, Navigate, Route, Routes, useNavigate, useParams } from 'react-router-dom'
import {
  Activity, ArrowLeft, Bell, CalendarClock, ChevronDown, ClipboardList,
  LayoutDashboard, LogOut, Menu, MessageSquare, Search, Send, X,
  Settings, ShieldCheck, Stethoscope, TicketCheck, Users, Phone,
  ArrowUpRight
} from 'lucide-react'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import PatientPortal from './PatientPortal'
import PatientChatPortal from './PatientChatPortal'
import { api, API } from './api'
import './App.css'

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
          <label>Username<input value={username} onChange={e => setUsername(e.target.value)} /></label>
          <label>Password<input type="password" value={password} onChange={e => setPassword(e.target.value)} /></label>
          {error && <div className="form-error">{error}</div>}
          <button className="primary full" type="submit">Sign in to hospital</button>
          <div className="demo-users">Doctor / nurse / admin demo accounts <span>Password: demo</span></div>
        </form>
        <NavLink className="portal-card patient-access-card" to="/patient">
          <div className="portal-card-icon"><Phone /></div>
          <div>
            <span className="portal-card-kicker">PATIENT</span>
            <h2>Call AIERA</h2>
            <p>Start a verified iPhone-style voice call with AIERA Care.</p>
          </div>
          <span className="portal-card-action">Start voice call <span aria-hidden="true">→</span></span>
        </NavLink>
        <NavLink className="portal-card patient-access-card" to="/patient-chat">
          <div className="portal-card-icon"><MessageSquare /></div>
          <div>
            <span className="portal-card-kicker">PATIENT</span>
            <h2>Message AIERA</h2>
            <p>Send a secure chat question and receive your doctor’s reply.</p>
          </div>
          <span className="portal-card-action">Open patient chat <span aria-hidden="true">→</span></span>
        </NavLink>
      </div>
    </main>
  </div>
}

function Shell({ auth, onLogout }: { auth: NonNullable<TokenState>; onLogout: () => void }) {
  const [sidebar, setSidebar] = useState(false)
  const [pendingEscalations, setPendingEscalations] = useState(0)
  const [notificationError, setNotificationError] = useState('')
  const [globalQuery, setGlobalQuery] = useState('')
  const [globalSearchError, setGlobalSearchError] = useState('')
  const navigate = useNavigate()
  useEffect(() => {
    let active = true
    const refresh = async () => {
      try {
        const tickets = await api('/tickets', auth.token)
        if (active) {
          setPendingEscalations(tickets.filter((ticket: any) => ['Open', 'Assigned', 'In Review'].includes(ticket.status)).length)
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
    ['/hospital/patients', 'Patients', Users], ['/hospital/records', 'Medical records', ClipboardList],
    ['/hospital/chats', 'Patient Chats', MessageSquare],
    ['/hospital/conversations', 'Conversations', Activity], ['/hospital/doctor', 'Doctor workspace', Stethoscope],
    ['/hospital/tickets', 'Escalations', TicketCheck], ['/hospital/followups', 'Follow-ups', CalendarClock],
    ['/hospital/agents', 'Agent activity', Activity], ['/hospital/settings', 'Settings', Settings],
  ] as const
  return <div className="app-shell">
    <aside className={sidebar ? 'sidebar open' : 'sidebar'}>
      <div className="brand brand-centered"><img className="brand-logo" src="/logo1-cropped.png" alt="Aiera Care" /><div><b>Aiera Care</b></div></div>
      <nav>{items.map(([to, label, Icon]) => <NavLink key={to} to={to} onClick={() => setSidebar(false)} end={to === '/hospital'}><Icon /><span className="nav-item-label">{label}{label === 'Escalations' && pendingEscalations > 0 && <b className="nav-count">{pendingEscalations}</b>}</span></NavLink>)}</nav>
      <div className="sidebar-hospital"><span>AIERA Multispeciality</span><b>OP Operations</b></div>
    </aside>
    {sidebar && <div className="sidebar-backdrop" onClick={() => setSidebar(false)} />}
    <main>
      <header className="topbar">
        <button className="icon-button menu-button" onClick={() => setSidebar(true)}><Menu /></button>
        <form className="global-search" onSubmit={searchRecords} title={globalSearchError || 'Search patients, OP ID or tickets'}>
          <Search /><input value={globalQuery} onFocus={() => setGlobalSearchError('')} onChange={event => setGlobalQuery(event.target.value)} placeholder="Search patients, OP ID or tickets" aria-label="Search patients, OP ID or tickets" />
          {globalSearchError && <span className="global-search-feedback" role="alert">{globalSearchError}</span>}
        </form>
        <div className="top-actions"><button className="icon-button notification-button" aria-label={notificationError || `${pendingEscalations} pending escalations`} title={notificationError || `${pendingEscalations} pending escalations`} onClick={() => navigate('/hospital/tickets')}><Bell />{pendingEscalations > 0 && <span className="notification-badge">{pendingEscalations}</span>}</button><div className="avatar">{auth.user.name.split(' ').map((n: string) => n[0]).join('').slice(0, 2)}</div><div className="user-meta"><b>{auth.user.name}</b><span>{auth.user.role}</span></div><button className="icon-button" onClick={onLogout} title="Sign out"><LogOut /></button></div>
      </header>
      <Routes>
        <Route path="" element={<Overview auth={auth} />} />
        <Route path="patients" element={<Patients auth={auth} />} />
        <Route path="patients/:id" element={<PatientDetail auth={auth} />} />
        <Route path="records" element={<Records auth={auth} />} />
        <Route path="conversations" element={<Conversations auth={auth} />} />
        <Route path="conversations/:id" element={<ConversationDetail auth={auth} />} />
        <Route path="doctor" element={<Doctor auth={auth} />} />
        <Route path="chats" element={<PatientChats auth={auth} />} />
        <Route path="tickets/:id" element={<TicketDetail auth={auth} />} />
        <Route path="tickets" element={<Tickets auth={auth} />} />
        <Route path="followups" element={<FollowUps auth={auth} />} />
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
  useEffect(() => { api('/dashboard', auth.token).then(setData).catch(() => {}) }, [auth.token])
  const daily = [{ d: 'Mon', v: 38 }, { d: 'Tue', v: 52 }, { d: 'Wed', v: 47 }, { d: 'Thu', v: 68 }, { d: 'Fri', v: 61 }, { d: 'Sat', v: 74 }, { d: 'Sun', v: 58 }]
  const escalations = [{ d: 'Mon', v: 4 }, { d: 'Tue', v: 7 }, { d: 'Wed', v: 5 }, { d: 'Thu', v: 9 }, { d: 'Fri', v: 6 }, { d: 'Sat', v: 8 }, { d: 'Sun', v: 3 }]
  return <Page title="Good morning, Arshath" subtitle="Here is what is happening across Aiera Care today." actions={<button className="secondary"><CalendarClock /> Nov 21, 2026 <ChevronDown /></button>}>
    <div className="metric-grid">
      {[
        ['Registered patients', data?.patients ?? '—', '+12 this month'],
        ['OP consultations', data?.consultations ?? '—', 'Today'],
        ['Active voice sessions', data?.active_sessions ?? '—', '3 verified'],
        ['Pending escalations', data?.pending ?? '—', '1 critical'],
        ['Resolved tickets', data?.resolved ?? '—', '+18% this week'],
        ['Upcoming follow-ups', data?.followups ?? '—', 'Next 7 days'],
      ].map((m, i) => <div className="metric" key={m[0]}><span>{m[0]}</span><div><b>{m[1]}</b>{i === 3 && <i className="alert-dot" />}</div><small>{m[2]}</small></div>)}
    </div>
    <div className="chart-grid">
      <div className="panel chart-panel"><div className="panel-head"><div><h3>Patient interactions</h3><p>Daily voice and conversation volume</p></div><span className="status neutral">Last 7 days</span></div>
        <ResponsiveContainer width="100%" height={220}><AreaChart data={daily}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="d" /><YAxis /><Tooltip /><Area type="monotone" dataKey="v" stroke="#DE4B4B" fill="#FCECEC" strokeWidth={2} /></AreaChart></ResponsiveContainer>
      </div>
      <div className="panel chart-panel"><div className="panel-head"><div><h3>Escalation trends</h3><p>Clinical handoffs by day</p></div><span className="status neutral">7 days</span></div>
        <ResponsiveContainer width="100%" height={220}><BarChart data={escalations}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="d" /><YAxis /><Tooltip /><Bar dataKey="v" fill="#DE4B4B" radius={[4,4,0,0]} /></BarChart></ResponsiveContainer>
      </div>
    </div>
  </Page>
}

function Patients({ auth }: { auth: NonNullable<TokenState> }) {
  const [rows, setRows] = useState<any[]>([])
  const [q, setQ] = useState('')
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const load = () => api(`/patients?q=${encodeURIComponent(q)}`, auth.token)
    .then(rows => { setRows(rows); setError('') })
    .catch(reason => setError(reason instanceof Error ? reason.message : 'Patients could not be loaded.'))
  useEffect(() => { load() }, [auth.token])
  const filteredRows = rows.filter(patient => !status || patient.status === status)
  return <Page title="Patients" subtitle="Search and manage registered OP patients" actions={<button className="primary" onClick={load}>Search</button>}>
    <div className="filters"><div className="table-search"><Search /><input value={q} onChange={e => setQ(e.target.value)} onKeyDown={event => { if (event.key === 'Enter') load() }} placeholder="Search name, patient ID or OP ID" /></div><select className="secondary patient-status-filter" value={status} onChange={event => setStatus(event.target.value)} aria-label="Filter patients by status"><option value="">All statuses</option>{['Active', 'Follow-up', 'High risk'].map(value => <option key={value} value={value}>{value}</option>)}</select></div>
    {error ? <div className="empty-state" role="alert">{error}</div>
      : <div className="table-card"><table><thead><tr><th>Patient</th><th>Patient ID</th><th>Age / Gender</th><th>Phone</th><th>Language</th><th>Latest OP</th><th>Status</th><th /></tr></thead><tbody>{filteredRows.map(p => <tr key={p.id}><td><b>{p.name}</b><small>{p.op_id}</small></td><td>{p.id}</td><td>{p.age == null ? 'Not provided' : p.age} / {p.gender}</td><td>{p.phone.replace(/(\+\d{2})\s(\d{5}).*/, '$1 ••••• $2')}</td><td>{p.language}</td><td>{p.latest_visit}</td><td><span className={`status ${p.status === 'High risk' ? 'high' : ''}`}>{p.status}</span></td><td><NavLink className="row-link" to={`/hospital/patients/${p.id}`}><ArrowUpRight /></NavLink></td></tr>)}{filteredRows.length === 0 && <tr><td colSpan={8}>No patients match the selected filters.</td></tr>}</tbody></table></div>}
  </Page>
}

function PatientDetail({ auth }: { auth: NonNullable<TokenState> }) {
  const { id } = useParams(); const [data, setData] = useState<any>(null)
  useEffect(() => { if (id) api(`/patients/${id}`, auth.token).then(setData) }, [id, auth.token])
  if (!data) return <div className="loading">Loading patient...</div>
  const p = data.patient
  return <Page title={p.name} subtitle={`${p.id} · ${p.op_id}`} actions={<div className="page-head-actions"><NavLink className="secondary" to="/hospital/patients"><ArrowLeft /> Back to patients</NavLink><button className="secondary"><CalendarClock /> Schedule follow-up</button></div>}>
    <div className="profile-layout"><div className="profile-main">
      <div className="profile-card"><div className="profile-avatar">{p.name.split(' ').map((n: string) => n[0]).join('')}</div><div><span className="status">{p.status}</span><h2>{p.name}</h2><p>{p.age == null ? 'Age not provided' : `${p.age} years`} · {p.gender} · {p.language}</p></div></div>
      <div className="panel"><div className="panel-head"><h3>OP consultation history</h3></div>{data.visits.map((v: any) => <div className="record-row" key={v.id}><div className="record-icon"><Stethoscope /></div><div><b>{v.department}</b><p>{v.summary}</p><small>{v.doctor} · {v.date} · {v.op_id}</small></div></div>)}</div>
    </div><aside className="profile-aside"><div className="panel"><h3>Patient information</h3><dl><dt>Phone</dt><dd>{p.phone}</dd><dt>Registered</dt><dd>{p.registered}</dd><dt>Allergies</dt><dd className="warning">{p.allergies}</dd></dl></div><div className="panel"><h3>Authorized records</h3>{data.records.map((r: any) => <div className="mini-record" key={r.id}><b>{r.title}</b><span>{r.record_type} · {r.date}</span></div>)}</div></aside></div>
  </Page>
}

function MedicalRecordCard({ record, auth, onSaved }: { record: any; auth: NonNullable<TokenState>; onSaved: (record: any) => void }) {
  const [editing, setEditing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [title, setTitle] = useState(record.title)
  const [recordType, setRecordType] = useState(record.record_type)
  const [details, setDetails] = useState(record.details)
  const canEdit = ['doctor', 'admin'].includes(auth.user.role)

  useEffect(() => {
    if (!editing) {
      setTitle(record.title)
      setRecordType(record.record_type)
      setDetails(record.details)
    }
  }, [record, editing])

  const save = async (event: FormEvent) => {
    event.preventDefault()
    if (!title.trim() || !recordType.trim() || !details.trim()) {
      setError('Title, record type, and details are required.')
      return
    }
    setSaving(true)
    setError('')
    try {
      const updated = await api(`/records/${encodeURIComponent(record.id)}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({ title: title.trim(), record_type: recordType.trim(), details: details.trim() }),
      })
      onSaved(updated)
      setEditing(false)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The medical record could not be saved.')
    } finally {
      setSaving(false)
    }
  }

  return <article className="panel record-detail">
    <div className="record-card-toolbar">
      <div className="record-title"><span>{record.record_type}</span><h3>{record.title}</h3></div>
      {canEdit && !editing && <button className="secondary" type="button" onClick={() => { setError(''); setEditing(true) }}>Edit record</button>}
    </div>
    {editing ? <form className="record-editor" onSubmit={save}>
      <label>Record title<input value={title} onChange={event => setTitle(event.target.value)} maxLength={200} required /></label>
      <label>Record type<input value={recordType} onChange={event => setRecordType(event.target.value)} maxLength={80} required /></label>
      <label>Details<textarea value={details} onChange={event => setDetails(event.target.value)} maxLength={5000} rows={5} required /></label>
      {error && <p className="form-error" role="alert">{error}</p>}
      <div className="record-editor-actions"><button className="secondary" type="button" disabled={saving} onClick={() => { setError(''); setEditing(false) }}>Cancel</button><button className="primary" type="submit" disabled={saving}>{saving ? 'Saving...' : 'Save changes'}</button></div>
    </form> : <p>{record.details}</p>}
    <footer><span>Source: {record.source}</span><span>{record.author}</span><span>{record.date}</span><span>{record.op_id}</span></footer>
  </article>
}

function Records({ auth }: { auth: NonNullable<TokenState> }) {
  const [patients, setPatients] = useState<any[]>([])
  const [selectedPatientId, setSelectedPatientId] = useState('')
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState('')
  const [editingDemographics, setEditingDemographics] = useState(false)
  const [demographics, setDemographics] = useState<any>(null)
  const [savingDemographics, setSavingDemographics] = useState(false)
  const [demographicMessage, setDemographicMessage] = useState('')

  useEffect(() => {
    api('/patients', auth.token).then(rows => {
      setPatients(rows)
      setSelectedPatientId(current => current && rows.some((patient: any) => patient.id === current)
        ? current
        : (rows.find((patient: any) => patient.id === 'PAT-1001') ?? rows[0])?.id ?? '')
    }).catch(reason => setError(reason instanceof Error ? reason.message : 'Patients could not be loaded.'))
  }, [auth.token])

  useEffect(() => {
    if (!selectedPatientId) {
      setData(null)
      return
    }
    setData(null)
    setError('')
    api(`/patients/${encodeURIComponent(selectedPatientId)}`, auth.token)
      .then(result => {
        setData(result)
        setDemographics(result.patient)
        setEditingDemographics(false)
        setDemographicMessage('')
      })
      .catch(reason => setError(reason instanceof Error ? reason.message : 'Patient records could not be loaded.'))
  }, [auth.token, selectedPatientId])

  const saveDemographics = async (event: FormEvent) => {
    event.preventDefault()
    if (!demographics?.name?.trim()) {
      setDemographicMessage('Patient name is required.')
      return
    }
    if (!window.confirm('Save these demographic changes? Existing consultation history and prescriptions will remain unchanged.')) return
    setSavingDemographics(true)
    setDemographicMessage('')
    try {
      const updated = await api(`/patients/${encodeURIComponent(selectedPatientId)}/demographics`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({
          name: demographics.name.trim(),
          phone: demographics.phone?.trim() || '',
          age: demographics.age === '' || demographics.age == null ? null : Number(demographics.age),
          date_of_birth: demographics.date_of_birth?.trim() || '',
          gender: demographics.gender?.trim() || '',
          address: demographics.address?.trim() || '',
          allergies: demographics.allergies?.trim() || '',
          status: demographics.status?.trim() || '',
        }),
      })
      setData((current: any) => ({ ...current, patient: updated }))
      setDemographics(updated)
      setEditingDemographics(false)
      setDemographicMessage('Demographic information saved successfully.')
    } catch (reason) {
      setDemographicMessage(reason instanceof Error ? reason.message : 'Demographic information could not be saved.')
    } finally {
      setSavingDemographics(false)
    }
  }

  return <Page title="Medical records" subtitle="Authorized, source-attributed patient records" actions={<NavLink className="secondary" to="/hospital/patients"><ArrowLeft /> Back to patients</NavLink>}>
    <div className="filters record-filters">
      <label className="patient-record-picker">Select patient by name, Patient ID or OP ID
        <select value={selectedPatientId} onChange={event => setSelectedPatientId(event.target.value)} aria-label="Select patient by name, Patient ID or OP ID">
          <option value="">Choose a patient</option>
          {patients.map(patient => <option key={patient.id} value={patient.id}>{patient.name} · {patient.id} · {patient.op_id}</option>)}
        </select>
      </label>
    </div>
    {error ? <div className="empty-state" role="alert">{error}</div>
      : !selectedPatientId ? <div className="empty-state">Select a patient to view their authorized records.</div>
      : !data ? <div className="loading">Loading patient records...</div>
      : <div className="records-layout">
        <aside className="patient-summary">
          <div className="patient-summary-head"><div><h3>{data.patient.name}</h3><p>{data.patient.id} · {data.patient.op_id}</p></div>{['doctor','admin'].includes(auth.user.role) && !editingDemographics && <button className="secondary" type="button" onClick={() => { setDemographics({ ...data.patient }); setEditingDemographics(true); setDemographicMessage('') }}>Edit patient</button>}</div>
          {editingDemographics && demographics ? <form className="demographic-editor" onSubmit={saveDemographics}>
            <label>Full name<input value={demographics.name || ''} onChange={event => setDemographics((current: any) => ({ ...current, name: event.target.value }))} required /></label>
            <label>Contact number<input value={demographics.phone || ''} onChange={event => setDemographics((current: any) => ({ ...current, phone: event.target.value }))} /></label>
            <label>Age<input type="number" min="0" max="130" value={demographics.age ?? ''} onChange={event => setDemographics((current: any) => ({ ...current, age: event.target.value }))} /></label>
            <label>Date of birth<input type="date" value={demographics.date_of_birth || ''} onChange={event => setDemographics((current: any) => ({ ...current, date_of_birth: event.target.value }))} /></label>
            <label>Gender<select value={demographics.gender || ''} onChange={event => setDemographics((current: any) => ({ ...current, gender: event.target.value }))}><option value="">Not specified</option><option>Female</option><option>Male</option><option>Other</option><option>Not specified</option></select></label>
            <label>Address<textarea value={demographics.address || ''} onChange={event => setDemographics((current: any) => ({ ...current, address: event.target.value }))} rows={3} /></label>
            <label>Allergies<input value={demographics.allergies || ''} onChange={event => setDemographics((current: any) => ({ ...current, allergies: event.target.value }))} /></label>
            <label>Status<select value={demographics.status || ''} onChange={event => setDemographics((current: any) => ({ ...current, status: event.target.value }))}><option>Active</option><option>Follow-up</option><option>High risk</option></select></label>
            {demographicMessage && <p className="form-error" role="alert">{demographicMessage}</p>}
            <div className="record-editor-actions"><button className="secondary" type="button" disabled={savingDemographics} onClick={() => { setEditingDemographics(false); setDemographicMessage('') }}>Cancel</button><button className="primary" type="submit" disabled={savingDemographics}>{savingDemographics ? 'Saving...' : 'Confirm and save'}</button></div>
          </form> : <dl><dt>Age</dt><dd>{data.patient.age ?? 'Not provided'}</dd><dt>Date of birth</dt><dd>{data.patient.date_of_birth || 'Not provided'}</dd><dt>Gender</dt><dd>{data.patient.gender}</dd><dt>Contact</dt><dd>{data.patient.phone}</dd><dt>Address</dt><dd>{data.patient.address || 'Not provided'}</dd><dt>Allergies</dt><dd>{data.patient.allergies}</dd></dl>}
          {demographicMessage && !editingDemographics && <p className="form-success" role="status">{demographicMessage}</p>}
        </aside>
        <div className="record-content">{data.records.map((r: any) => <MedicalRecordCard key={r.id} record={r} auth={auth} onSaved={updated => setData((current: any) => ({ ...current, records: current.records.map((item: any) => item.id === updated.id ? updated : item) }))} />)}</div>
      </div>}
  </Page>
}

function Conversations({ auth }: { auth: NonNullable<TokenState> }) {
  const [rows, setRows] = useState<any[]>([])
  useEffect(() => { api('/conversations', auth.token).then(setRows) }, [auth.token])
  return <Page title="Conversations" subtitle="Patient-initiated voice and phone support history">
    <div className="table-card"><table><thead><tr><th>Conversation</th><th>Patient / OP</th><th>Channel</th><th>Language</th><th>Started</th><th>Duration</th><th>Status</th><th>Responsible agent</th><th /></tr></thead><tbody>{rows.map(c => <tr key={c.id}><td><b>{c.id}</b></td><td>{c.patient_id}<small>{c.op_id}</small></td><td>{c.channel}</td><td>{c.language}</td><td>{c.start_time}</td><td>{c.duration}</td><td><span className={`status ${c.status === 'Escalated' ? 'high' : ''}`}>{c.status}</span></td><td>{c.agent}</td><td><NavLink className="row-link" to={`/hospital/conversations/${c.id}`}><ArrowUpRight /></NavLink></td></tr>)}</tbody></table></div>
  </Page>
}

function ConversationDetail({ auth }: { auth: NonNullable<TokenState> }) {
  const { id } = useParams(); const [data, setData] = useState<any>(null)
  useEffect(() => { if (id) api(`/conversations/${id}`, auth.token).then(setData) }, [id, auth.token])
  if (!data) return <div className="loading">Loading conversation...</div>
  return <Page title={data.conversation.id} subtitle={`${data.conversation.patient_id} · ${data.conversation.op_id}`} actions={<div className="page-head-actions"><NavLink className="secondary" to="/hospital/conversations"><ArrowLeft /> Back to conversations</NavLink><span className="status high">{data.conversation.status}</span></div>}>
    <div className="detail-grid"><div className="panel transcript-detail"><div className="panel-head"><h3>Transcript</h3><span>{data.conversation.duration}</span></div>{data.messages.length ? data.messages.map((m: any) => <div className="message" key={m.id}><div className="message-meta"><b>{m.speaker}</b><span>{m.timestamp}</span></div><p>{m.text}</p></div>) : <div className="empty-mini"><Activity /><p>No transcript messages recorded.</p></div>}</div><div className="panel"><div className="panel-head"><h3>Agent timeline</h3></div><div className="timeline">{data.logs.map((l: any) => <div className="timeline-item" key={l.id}><span /><div><b>{l.agent}</b><p>{l.event}</p><small>{l.outcome} · {l.duration_ms} ms</small></div></div>)}</div></div></div>
  </Page>
}

function PatientChats({ auth }: { auth: NonNullable<TokenState> }) {
  const [rows, setRows] = useState<any[]>([])
  const [status, setStatus] = useState('')
  const [priority, setPriority] = useState('')
  const [error, setError] = useState('')
  const load = () => api('/tickets', auth.token)
    .then(all => setRows(all.filter((ticket: any) => ticket.source === 'PATIENT CHAT')))
    .catch(reason => setError(reason instanceof Error ? reason.message : 'Patient chats could not be loaded.'))
  useEffect(() => { load() }, [auth.token])
  const filtered = rows.filter(row =>
    (!status || row.status === status) &&
    (!priority || row.priority === priority)
  )
  return <Page title="Patient Chats" subtitle="Two-way asynchronous questions submitted through the patient portal"
    actions={<button className="secondary" onClick={load}>Refresh</button>}>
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
        <div className="ticket-head"><b>{ticket.id}</b><div className="ticket-labels"><span className="call-origin">Patient chat</span><span className={`priority ${ticket.priority.toLowerCase() === 'critical' ? 'critical' : ''}`}>{ticket.priority}</span></div></div>
        <h3>{ticket.patient_name}</h3><p className="ticket-question">{ticket.question}</p><p>{ticket.reason}</p>
        <dl><dt>Patient / OP ID</dt><dd>{ticket.patient_id} · {ticket.op_id}</dd><dt>Updated</dt><dd>{ticket.created}</dd></dl>
        <div className="ticket-actions"><span className="status neutral">{ticket.status}</span><NavLink className="primary" to={`/hospital/tickets/${encodeURIComponent(ticket.id)}`}><MessageSquare /> Open chat</NavLink></div>
      </article>)}{filtered.length === 0 && <div className="empty-state">No patient chat queries match these filters.</div>}</div>}
  </Page>
}

function Tickets({ auth }: { auth: NonNullable<TokenState> }) {
  const [rows, setRows] = useState<any[]>([])
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const load = () => api(`/tickets?status=${encodeURIComponent(status)}`, auth.token)
    .then(rows => { setRows(rows); setError('') })
    .catch(reason => setError(reason instanceof Error ? reason.message : 'Escalations could not be loaded.'))
  useEffect(() => { load() }, [auth.token, status])
  return <Page title="Escalations" subtitle="Patient questions that need care-team review" actions={<button className="secondary" onClick={load}>Refresh</button>}>
    <div className="filters"><button className="secondary" onClick={() => setStatus('')}>All tickets</button>{['Open','Assigned','In Review','Awaiting Patient','Resolved','Closed','Reopened'].map(s => <button key={s} className={status === s ? 'filter active' : 'filter'} onClick={() => setStatus(s)}>{s}</button>)}</div>
    {error ? <div className="empty-state" role="alert">{error}</div>
      : <div className="ticket-grid">{rows.map(t => <article className="panel ticket-card" key={t.id}>
        <div className="ticket-head"><b>{t.id}</b><div className="ticket-labels">{t.channel?.toLowerCase().includes('call') || t.channel?.toLowerCase().includes('phone') ? <span className="call-origin">Phone call</span> : null}<span className={`priority ${t.priority.toLowerCase() === 'critical' ? 'critical' : ''}`}>{t.priority}</span></div></div>
        <h3>{t.patient_name}</h3><p className="ticket-question">{t.question}</p><p>{t.reason}</p>
        <dl><dt>Patient / OP ID</dt><dd>{t.patient_id} · {t.op_id}</dd><dt>Department</dt><dd>{t.department}</dd><dt>Assignee</dt><dd>{t.assignee || 'Unassigned'}</dd></dl>
        <div className="ticket-actions"><span className="status neutral">{t.status}</span><NavLink className="primary" to={`/hospital/tickets/${encodeURIComponent(t.id)}`}><MessageSquare /> Open chat</NavLink></div>
      </article>)}</div>}
  </Page>
}

function TicketDetail({ auth }: { auth: NonNullable<TokenState> }) {
  const { id } = useParams()
  const [data, setData] = useState<any>(null)
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const [showPatientRecord, setShowPatientRecord] = useState(false)

  const load = () => {
    if (!id) return
    api(`/tickets/${encodeURIComponent(id)}`, auth.token)
      .then(setData)
      .catch(reason => setError(reason instanceof Error ? reason.message : 'This escalation could not be loaded.'))
  }
  useEffect(() => { load() }, [auth.token, id])

  const sendResponse = async (event: FormEvent) => {
    event.preventDefault()
    const text = draft.trim()
    if (!text || !id) return
    setSaving(true)
    setError('')
    try {
      await api(`/tickets/${encodeURIComponent(id)}/messages`, auth.token, {
        method: 'POST',
        body: JSON.stringify({ text }),
      })
      setDraft('')
      setData(await api(`/tickets/${encodeURIComponent(id)}`, auth.token))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The response could not be sent.')
    } finally {
      setSaving(false)
    }
  }

  const updateStatus = async (nextStatus: string) => {
    if (!id) return
    setError('')
    try {
      await api(`/tickets/${encodeURIComponent(id)}`, auth.token, {
        method: 'PATCH',
        body: JSON.stringify({ status: nextStatus }),
      })
      setData(await api(`/tickets/${encodeURIComponent(id)}`, auth.token))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The escalation status could not be updated.')
    }
  }

  if (error && !data) return <div className="loading" role="alert">{error}</div>
  if (!data) return <div className="loading">Loading escalation...</div>

  const { ticket } = data
  const thread = [...data.messages]
  if (!thread.some((message: any) => message.speaker === 'Patient' && message.text === ticket.question)) {
    thread.unshift({ id: `ticket-${ticket.id}`, speaker: 'Patient', text: ticket.question, timestamp: ticket.created })
  }
  if (ticket.doctor_response && !thread.some((message: any) => message.text === ticket.doctor_response)) {
    thread.push({ id: `response-${ticket.id}`, speaker: 'Care team', text: ticket.doctor_response, timestamp: ticket.created })
  }

  return <Page title={`Escalation ${ticket.id}`} subtitle={`${ticket.patient_name} · ${ticket.patient_id} · ${ticket.op_id}`} actions={<NavLink className="secondary" to="/hospital/tickets"><ArrowLeft /> Back to escalations</NavLink>}>
    <div className="escalation-layout">
      <section className="panel escalation-chat">
        <div className="panel-head"><div><h3>Patient conversation</h3><p>Call transcript and care-team replies</p></div><span className={`priority ${ticket.priority.toLowerCase() === 'critical' ? 'critical' : ''}`}>{ticket.priority}</span></div>
        <div className="escalation-thread" aria-live="polite">
          {thread.map((message: any) => <div className={`escalation-message ${message.speaker === 'Patient' ? 'patient' : message.speaker === 'AIERA' ? 'assistant' : 'care-team'}`} key={message.id}>
            <div className="message-meta"><b>{message.speaker}</b><span>{message.timestamp}</span></div>
            <p>{message.text}</p>
          </div>)}
        </div>
        <form className="escalation-reply" onSubmit={sendResponse}>
          <input value={draft} onChange={event => setDraft(event.target.value)} maxLength={2000} placeholder="Write a response for the patient..." aria-label="Care team response" />
          <button className="primary" type="submit" disabled={!draft.trim() || saving}><Send /> {saving ? 'Sending...' : 'Send reply'}</button>
        </form>
        {error && <p className="form-error" role="alert">{error}</p>}
      </section>
      <aside className="panel escalation-context">
        <h3>Request details</h3>
        <dl><dt>Reason for escalation</dt><dd>{ticket.reason}</dd><dt>Department</dt><dd>{ticket.department}</dd><dt>Received</dt><dd>{ticket.created}</dd><dt>Source</dt><dd>{ticket.channel || 'Unknown'}</dd><dt>Assignee</dt><dd>{ticket.assignee || 'Unassigned'}</dd></dl>
        <label className="ticket-status-picker">Request status
          <select value={ticket.status} onChange={event => updateStatus(event.target.value)}>
            {['Open','Assigned','In Review','Awaiting Patient','Resolved','Closed','Reopened'].map(value => <option key={value}>{value}</option>)}
          </select>
        </label>
        <button className="secondary" type="button" onClick={() => setShowPatientRecord(true)}>Open patient record</button>
      </aside>
    </div>
    {showPatientRecord && <PatientRecordDrawer auth={auth} patientId={ticket.patient_id} onClose={() => setShowPatientRecord(false)} />}
  </Page>
}

function PatientRecordDrawer({ auth, patientId, onClose }: { auth: NonNullable<TokenState>; patientId: string; onClose: () => void }) {
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    api(`/patients/${encodeURIComponent(patientId)}`, auth.token)
      .then(result => { if (active) setData(result) })
      .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Patient record could not be loaded.') })
    return () => { active = false }
  }, [auth.token, patientId])

  return <div className="record-drawer-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) onClose() }}>
    <aside className="record-drawer" role="dialog" aria-modal="true" aria-labelledby="record-drawer-title">
      <header><div><span>AUTHORIZED PATIENT RECORD</span><h2 id="record-drawer-title">{data?.patient?.name || 'Patient record'}</h2><p>{data?.patient ? `${data.patient.id} · ${data.patient.op_id}` : patientId}</p></div><button className="icon-button" type="button" onClick={onClose} aria-label="Close patient record"><X /></button></header>
      {error ? <div className="empty-state" role="alert">{error}</div>
        : !data ? <div className="loading">Loading patient record...</div>
        : <div className="record-drawer-content">
          <section><h3>Patient information</h3><dl><dt>Age / Gender</dt><dd>{data.patient.age ?? 'Not provided'} / {data.patient.gender}</dd><dt>Allergies</dt><dd>{data.patient.allergies || 'None recorded'}</dd><dt>Phone</dt><dd>{data.patient.phone}</dd></dl></section>
          <section><h3>OP consultation history</h3>{data.visits.length ? data.visits.map((visit: any) => <article className="drawer-record" key={visit.id}><b>{visit.department}</b><p>{visit.summary}</p><small>{visit.doctor} · {visit.date} · {visit.op_id}</small></article>) : <p className="drawer-empty">No consultations recorded.</p>}</section>
          <section><h3>Medical records</h3>{data.records.length ? data.records.map((record: any) => <article className="drawer-record" key={record.id}><b>{record.title}</b><p>{record.details}</p><small>{record.record_type} · {record.author} · {record.date}</small></article>) : <p className="drawer-empty">No medical records recorded.</p>}</section>
        </div>}
    </aside>
  </div>
}

function Doctor({ auth }: { auth: NonNullable<TokenState> }) {
  void auth
  return <Page title="Doctor workspace" subtitle="Your consultations, escalations and follow-up requests" actions={<button className="secondary"><CalendarClock /> Today's schedule</button>}><div className="doctor-layout"><div className="panel"><div className="panel-head"><h3>Today's OP consultations</h3><span>3 patients</span></div>{[{n:'Lakshmi Narayanan',t:'09:30',r:'OP-240817',d:'Hypertension review'},{n:'Rahul Menon',t:'10:15',r:'OP-241103',d:'Abdominal pain'},{n:'Meera Iyer',t:'11:00',r:'OP-251021',d:'Post-cardiac review'}].map(p=><div className="consult-row" key={p.r}><b>{p.t}</b><div><strong>{p.n}</strong><span>{p.r} · {p.d}</span></div><button className="secondary">Open</button></div>)}</div><div className="panel"><div className="panel-head"><h3>Priority escalations</h3><span className="priority critical">Critical</span></div><div className="doctor-ticket"><b>TKT-1047</b><p>Possible emergency symptoms reported in CONV-7229.</p><NavLink to="/hospital/tickets">Review ticket</NavLink></div></div></div></Page>
}

function FollowUps({ auth }: { auth: NonNullable<TokenState> }) {
  const [rows, setRows] = useState<any[]>([])
  const load = () => api('/followups', auth.token).then(setRows)
  useEffect(() => { load() }, [auth.token])
  const update = async (id: string, patch: any) => { await api(`/followups/${id}`, auth.token, { method:'PATCH', body:JSON.stringify(patch) }); load() }
  return <Page title="Follow-ups" subtitle="Doctor-approved reminders and completion status" actions={<button className="primary" onClick={load}>Refresh</button>}><div className="table-card"><table><thead><tr><th>Follow-up</th><th>Patient / OP</th><th>Approved instruction</th><th>Scheduled</th><th>Reminder</th><th>Channel</th><th>Completion</th><th /></tr></thead><tbody>{rows.map(f => <tr key={f.id}><td><b>{f.id}</b></td><td>{f.patient_id}<small>{f.op_id}</small></td><td className="instruction">{f.instruction}</td><td>{f.scheduled}</td><td><span className="status">{f.reminder}</span></td><td>{f.channel}</td><td><select value={f.completion} onChange={e => update(f.id,{ completion:e.target.value })}><option>Pending</option><option>Completed</option><option>Missed</option></select></td><td><button className="row-link" onClick={() => update(f.id,{ reminder:'Sent' })}><ArrowUpRight /></button></td></tr>)}</tbody></table></div></Page>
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

export default function App() {
  const [auth, setAuth] = useState<TokenState>(() => {
    const raw = localStorage.getItem('aiera-auth')
    return raw ? JSON.parse(raw) : null
  })
  const login = (value: TokenState) => { setAuth(value); if (value) localStorage.setItem('aiera-auth', JSON.stringify(value)) }
  const logout = () => { setAuth(null); localStorage.removeItem('aiera-auth') }
  return <BrowserRouter><Routes>
    <Route path="/patient/*" element={<PatientPortal />} />
    <Route path="/patient-chat" element={<PatientChatPortal />} />
    <Route path="/hospital/*" element={auth ? <Shell auth={auth} onLogout={logout} /> : <Login onLogin={login} />} />
    <Route path="*" element={<Navigate to="/hospital" replace />} />
  </Routes></BrowserRouter>
}
