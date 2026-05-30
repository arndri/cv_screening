import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  BriefcaseBusiness,
  CheckCircle2,
  Download,
  FileText,
  Loader2,
  RefreshCw,
  ArrowLeft,
  CalendarClock,
  Mail,
  MessageCircle,
  Settings2,
  Trash2,
  Upload,
  XCircle
} from "lucide-react";
import "./styles.css";

type Job = {
  id: number;
  title: string;
  description: string;
  requirements: Record<string, unknown>;
  weights: Record<string, number>;
  created_at: string;
};

type Candidate = {
  id: number;
  job_id: number;
  filename: string;
  profile: Record<string, any>;
  scores: Record<string, number>;
  composite_score: number;
  rank: number | null;
  pass_hard_requirements: boolean;
  explanation: string;
  rejection_reasons: string[];
  created_at: string;
};

type Health = {
  status: string;
  database: string;
  llm_provider: string;
  llm_model: string;
  openai_configured: boolean;
  deepseek_configured: boolean;
};

type PortalStub = {
  status: string;
  message: string;
  sources: Array<{ name: string; status: string; description: string }>;
};

type LlmConfig = {
  provider: string;
  model: string;
  openai_model: string;
  deepseek_model: string;
  openai_configured: boolean;
  deepseek_configured: boolean;
};

const API = "/api";

function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [llmConfig, setLlmConfig] = useState<LlmConfig | null>(null);
  const [portalStub, setPortalStub] = useState<PortalStub | null>(null);
  const [weights, setWeights] = useState({
    semantic_skill_match: 40,
    experience_relevance: 35,
    education_fit: 15,
    semantic_profile_match: 10
  });
  const [provider, setProvider] = useState("openai");
  const [model, setModel] = useState("gpt-5-mini");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<number | null>(null);
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [selectedCandidate, setSelectedCandidate] = useState<Candidate | null>(null);
  const [title, setTitle] = useState("QC Engineer");
  const [description, setDescription] = useState(sampleDescription);
  const [files, setFiles] = useState<FileList | null>(null);
  const [interviewQuestions, setInterviewQuestions] = useState<Record<number, string[]>>({});
  const [scheduleCandidate, setScheduleCandidate] = useState<Candidate | null>(null);
  const [inviteResult, setInviteResult] = useState<{ channel: string; contact: string | null; scheduled_at: string; message: string } | null>(null);
  const [loading, setLoading] = useState("");
  const [error, setError] = useState("");

  const selectedJob = useMemo(
    () => jobs.find((job) => job.id === selectedJobId) || null,
    [jobs, selectedJobId]
  );

  useEffect(() => {
    void refreshAll();
  }, []);

  useEffect(() => {
    if (selectedJobId) {
      void loadCandidates(selectedJobId);
    } else {
      setCandidates([]);
      setSelectedCandidate(null);
      setScheduleCandidate(null);
    }
  }, [selectedJobId]);

  async function refreshAll() {
    setError("");
    const [healthResponse, configResponse, portalResponse, jobsResponse] = await Promise.all([
      fetch(`${API}/health`),
      fetch(`${API}/llm-config`),
      fetch(`${API}/portal-sources`),
      fetch(`${API}/jobs`)
    ]);
    if (healthResponse.ok) setHealth(await healthResponse.json());
    if (configResponse.ok) {
      const config = await configResponse.json();
      setLlmConfig(config);
      setProvider(config.provider);
      setModel(config.model);
    }
    if (portalResponse.ok) setPortalStub(await portalResponse.json());
    if (jobsResponse.ok) {
      const nextJobs = await jobsResponse.json();
      setJobs(nextJobs);
      setSelectedJobId((current) => current ?? nextJobs[0]?.id ?? null);
    }
  }

  async function loadCandidates(jobId: number) {
    const response = await fetch(`${API}/jobs/${jobId}/candidates`);
    if (response.ok) {
      const nextCandidates = await response.json();
      setCandidates(nextCandidates);
      setSelectedCandidate((current) => {
        if (!current) return null;
        return nextCandidates.find((candidate: Candidate) => candidate.id === current.id) ?? null;
      });
    }
  }

  useEffect(() => {
    if (selectedJob) {
      setWeights({
        semantic_skill_match: Math.round(Number(selectedJob.weights?.semantic_skill_match ?? 0.4) * 100),
        experience_relevance: Math.round(Number(selectedJob.weights?.experience_relevance ?? 0.35) * 100),
        education_fit: Math.round(Number(selectedJob.weights?.education_fit ?? 0.15) * 100),
        semantic_profile_match: Math.round(Number(selectedJob.weights?.semantic_profile_match ?? 0.1) * 100)
      });
    }
  }, [selectedJob?.id]);

  async function createJob(event: React.FormEvent) {
    event.preventDefault();
    setLoading("Creating job");
    setError("");
    try {
      const response = await fetch(`${API}/jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, description })
      });
      if (!response.ok) throw new Error(await response.text());
      const job = await response.json();
      setJobs((items) => [job, ...items]);
      setSelectedJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create job");
    } finally {
      setLoading("");
    }
  }

  async function uploadCvs(event: React.FormEvent) {
    event.preventDefault();
    if (!selectedJobId || !files?.length) return;
    setLoading("Processing CVs");
    setError("");
    try {
      const formData = new FormData();
      Array.from(files).forEach((file) => formData.append("files", file));
      const response = await fetch(`${API}/jobs/${selectedJobId}/cvs`, {
        method: "POST",
        body: formData
      });
      if (!response.ok) throw new Error(await response.text());
      await loadCandidates(selectedJobId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload CVs");
    } finally {
      setLoading("");
    }
  }

  async function processSampleBatch() {
    if (!selectedJobId) return;
    setLoading("Processing cv_sample batch");
    setError("");
    try {
      const response = await fetch(`${API}/jobs/${selectedJobId}/batch/cv-sample`, {
        method: "POST"
      });
      if (!response.ok) throw new Error(await response.text());
      await loadCandidates(selectedJobId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to process cv_sample batch");
    } finally {
      setLoading("");
    }
  }

  async function saveWeights() {
    if (!selectedJobId) return;
    setLoading("Updating weights");
    setError("");
    try {
      const response = await fetch(`${API}/jobs/${selectedJobId}/weights`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          semantic_skill_match: weights.semantic_skill_match / 100,
          experience_relevance: weights.experience_relevance / 100,
          education_fit: weights.education_fit / 100,
          semantic_profile_match: weights.semantic_profile_match / 100
        })
      });
      if (!response.ok) throw new Error(await response.text());
      await refreshAll();
      await loadCandidates(selectedJobId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update weights");
    } finally {
      setLoading("");
    }
  }

  async function saveModelConfig(event: React.FormEvent) {
    event.preventDefault();
    setLoading("Updating model");
    setError("");
    try {
      const response = await fetch(`${API}/llm-config`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider, model })
      });
      if (!response.ok) throw new Error(await response.text());
      const config = await response.json();
      setLlmConfig(config);
      setProvider(config.provider);
      setModel(config.model);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update model");
    } finally {
      setLoading("");
    }
  }

  async function resetCandidateData() {
    const confirmed = window.confirm("Delete all candidate records and uploaded CV files?");
    if (!confirmed) return;
    setLoading("Resetting candidate data");
    setError("");
    try {
      const response = await fetch(`${API}/candidates`, { method: "DELETE" });
      if (!response.ok) throw new Error(await response.text());
      setCandidates([]);
      setSelectedCandidate(null);
      setScheduleCandidate(null);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reset candidate data");
    } finally {
      setLoading("");
    }
  }

  async function deleteJob(job: Job) {
    const confirmed = window.confirm(`Delete job "${job.title}" and all of its candidates?`);
    if (!confirmed) return;
    setLoading("Deleting job");
    setError("");
    try {
      const response = await fetch(`${API}/jobs/${job.id}`, { method: "DELETE" });
      if (!response.ok) throw new Error(await response.text());
      setCandidates([]);
      setSelectedCandidate(null);
      setScheduleCandidate(null);
      setJobs((items) => {
        const nextJobs = items.filter((item) => item.id !== job.id);
        if (selectedJobId === job.id) {
          setSelectedJobId(nextJobs[0]?.id ?? null);
        }
        return nextJobs;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete job");
    } finally {
      setLoading("");
    }
  }

  return (
    <main>
      <header className="topbar">
        <div>
          <h1>Automated CV Screening</h1>
          <p>JD parsing, CV extraction, scoring, ranking, and explainable shortlists.</p>
        </div>
        <div className="status">
          <span className={health?.database === "ok" ? "dot ok" : "dot"} />
          <span>{health ? `${health.llm_provider} ${health.llm_model} / Postgres ${health.database}` : "Checking services"}</span>
          <button type="button" className="iconButton" onClick={() => void refreshAll()} title="Refresh">
            <RefreshCw size={18} />
          </button>
        </div>
      </header>

      {error && <div className="alert">{error}</div>}
      {loading && (
        <div className="loading">
          <Loader2 size={18} className="spin" />
          {loading}
        </div>
      )}

      <section className="layout">
        <aside className="sidePanel">
          <form onSubmit={createJob} className="formBlock">
            <h2><BriefcaseBusiness size={18} /> Job Criteria</h2>
            <label>
              Role title
              <input value={title} onChange={(event) => setTitle(event.target.value)} />
            </label>
            <label>
              Job description
              <textarea value={description} onChange={(event) => setDescription(event.target.value)} />
            </label>
            <button type="submit" disabled={Boolean(loading)}>
              <FileText size={18} />
              Create Job
            </button>
          </form>

          <div className="formBlock">
            <h2><BriefcaseBusiness size={18} /> Open Jobs</h2>
            <div className="jobList">
              {jobs.map((job) => (
                <div className={job.id === selectedJobId ? "jobRow active" : "jobRow"} key={job.id}>
                  <button
                    type="button"
                    className="job"
                    onClick={() => setSelectedJobId(job.id)}
                  >
                    <strong>{job.title}</strong>
                    <span>{new Date(job.created_at).toLocaleString()}</span>
                  </button>
                  <button
                    type="button"
                    className="jobDelete"
                    onClick={() => void deleteJob(job)}
                    title="Delete job"
                  >
                    <Trash2 size={16} />
                  </button>
                </div>
              ))}
              {!jobs.length && <p className="muted">No jobs yet.</p>}
            </div>
          </div>

          {portalStub && (
            <div className="formBlock">
              <h2><Upload size={18} /> Candidate Intake</h2>
              <p className="muted smallText">{portalStub.message}</p>
              <div className="portalList">
                {portalStub.sources.map((source) => (
                  <div key={source.name} className="portalItem">
                    <strong>{source.name}</strong>
                    <span>{source.status}</span>
                    <p>{source.description}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          <form onSubmit={saveModelConfig} className="formBlock modelForm">
            <h2><Settings2 size={18} /> Model</h2>
            <label>
              Provider
              <select value={provider} onChange={(event) => {
                const nextProvider = event.target.value;
                setProvider(nextProvider);
                setModel(nextProvider === "deepseek" ? (llmConfig?.deepseek_model || "deepseek-v4-flash") : (llmConfig?.openai_model || "gpt-5-mini"));
              }}>
                <option value="openai" disabled={llmConfig ? !llmConfig.openai_configured : false}>OpenAI / ChatGPT</option>
                <option value="deepseek" disabled={llmConfig ? !llmConfig.deepseek_configured : false}>DeepSeek</option>
              </select>
            </label>
            <label>
              Model
              <input
                list={provider === "deepseek" ? "deepseek-models" : "openai-models"}
                value={model}
                onChange={(event) => setModel(event.target.value)}
              />
            </label>
            <datalist id="openai-models">
              <option value="gpt-5-mini" />
              <option value="gpt-4o-mini" />
              <option value="gpt-4.1-mini" />
            </datalist>
            <datalist id="deepseek-models">
              <option value="deepseek-v4-flash" />
              <option value="deepseek-chat" />
              <option value="deepseek-reasoner" />
            </datalist>
            <button type="submit" disabled={Boolean(loading)}>
              <Settings2 size={18} />
              Apply Model
            </button>
            <p className="muted smallText">
              Active: {llmConfig ? `${llmConfig.provider} / ${llmConfig.model}` : "loading"}
            </p>
          </form>

          {selectedJob && (
            <div className="formBlock">
              <h2><Settings2 size={18} /> Scoring Weights</h2>
              <WeightSlider label="Skills" value={weights.semantic_skill_match} onChange={(value) => setWeights((item) => ({ ...item, semantic_skill_match: value }))} />
              <WeightSlider label="Experience" value={weights.experience_relevance} onChange={(value) => setWeights((item) => ({ ...item, experience_relevance: value }))} />
              <WeightSlider label="Education" value={weights.education_fit} onChange={(value) => setWeights((item) => ({ ...item, education_fit: value }))} />
              <WeightSlider label="Semantic" value={weights.semantic_profile_match} onChange={(value) => setWeights((item) => ({ ...item, semantic_profile_match: value }))} />
              <p className="muted smallText">Total: {Object.values(weights).reduce((sum, value) => sum + value, 0)}%</p>
              <button type="button" disabled={Boolean(loading)} onClick={() => void saveWeights()}>
                Apply Weights
              </button>
            </div>
          )}
        </aside>

        <section className="workspace">
          <div className="panel">
            <div className="panelHeader">
              <div>
                <h2>{selectedJob?.title || "Select or create a job"}</h2>
                <p>{selectedJob ? `${candidates.length} candidates ranked` : "Create a job to begin."}</p>
              </div>
              {selectedJob && (
                <div className="panelActions">
                  <button type="button" className="dangerButton" onClick={() => void resetCandidateData()}>
                    <Trash2 size={18} />
                    Reset Candidates
                  </button>
                  <a className="buttonLink" href={`${API}/jobs/${selectedJob.id}/export`}>
                    <Download size={18} />
                    Export CSV
                  </a>
                </div>
              )}
            </div>

            {selectedJob && (
              <div className="uploadStack">
                <form className="uploadBox" onSubmit={uploadCvs}>
                  <Upload size={22} />
                  <input
                    type="file"
                    multiple
                    accept=".pdf,.docx,.txt"
                    onChange={(event) => setFiles(event.target.files)}
                  />
                  <button type="submit" disabled={!files?.length || Boolean(loading)}>
                    Process CVs
                  </button>
                </form>
                <button type="button" className="secondaryButton" onClick={() => void processSampleBatch()} disabled={Boolean(loading)}>
                  <Upload size={18} />
                  Process cv_sample Folder
                </button>
              </div>
            )}
          </div>

          {selectedJob && (
            <div className="requirements">
              <h2>Parsed Requirements</h2>
              <Requirement label="Required skills" value={selectedJob.requirements.required_skills} />
              <Requirement label="Preferred skills" value={selectedJob.requirements.preferred_skills} />
              <Requirement label="Minimum experience" value={selectedJob.requirements.minimum_years_experience} />
              <Requirement label="Hard requirements" value={selectedJob.requirements.hard_requirements} />
            </div>
          )}

          {scheduleCandidate ? (
            <ScheduleInterviewView
              candidate={scheduleCandidate}
              inviteResult={inviteResult}
              loading={loading === "Generating interview invite"}
              onBack={() => {
                setScheduleCandidate(null);
                setInviteResult(null);
              }}
              onInvite={async (channel, scheduledAt) => {
                setLoading("Generating interview invite");
                setError("");
                try {
                  const response = await fetch(`${API}/candidates/${scheduleCandidate.id}/interview-invite`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ channel, scheduled_at: scheduledAt })
                  });
                  if (!response.ok) throw new Error(await response.text());
                  setInviteResult(await response.json());
                } catch (err) {
                  setError(err instanceof Error ? err.message : "Failed to generate interview invite");
                } finally {
                  setLoading("");
                }
              }}
            />
          ) : selectedCandidate ? (
            <CandidateDetail
              candidate={selectedCandidate}
              questions={interviewQuestions[selectedCandidate.id] || []}
              loading={loading === "Generating interview questions"}
              onBack={() => setSelectedCandidate(null)}
              onSchedule={() => {
                setScheduleCandidate(selectedCandidate);
                setInviteResult(null);
              }}
              onGenerateQuestions={async () => {
                setLoading("Generating interview questions");
                setError("");
                try {
                  const response = await fetch(`${API}/candidates/${selectedCandidate.id}/interview-questions`, {
                    method: "POST"
                  });
                  if (!response.ok) throw new Error(await response.text());
                  const data = await response.json();
                  setInterviewQuestions((items) => ({ ...items, [selectedCandidate.id]: data.questions || [] }));
                } catch (err) {
                  setError(err instanceof Error ? err.message : "Failed to generate interview questions");
                } finally {
                  setLoading("");
                }
              }}
            />
          ) : (
            <div className="candidateGrid">
              {candidates.map((candidate) => (
                <CandidateCard
                  key={candidate.id}
                  candidate={candidate}
                  selected={false}
                  onSelect={() => setSelectedCandidate(candidate)}
                />
              ))}
            </div>
          )}
        </section>
      </section>
    </main>
  );
}

function Requirement({ label, value }: { label: string; value: unknown }) {
  const text = Array.isArray(value) ? value.join(", ") : String(value ?? "Not specified");
  return (
    <div>
      <span>{label}</span>
      <strong>{text || "Not specified"}</strong>
    </div>
  );
}

function WeightSlider({ label, value, onChange }: { label: string; value: number; onChange: (value: number) => void }) {
  return (
    <label>
      <span className="rangeLabel"><span>{label}</span><strong>{value}%</strong></span>
      <input type="range" min="0" max="100" value={value} onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}

function CandidateCard({
  candidate,
  selected,
  onSelect
}: {
  candidate: Candidate;
  selected: boolean;
  onSelect: () => void;
}) {
  const profile = candidate.profile || {};
  const status = String(candidate.scores?.status || (candidate.pass_hard_requirements ? "pass" : "fail"));
  const skills = Array.isArray(profile.skills) ? profile.skills.slice(0, 8) : [];
  return (
    <article className={selected ? "candidate selected" : "candidate"} onClick={onSelect}>
      <div className="candidateTop">
        <div>
          <span className="rank">#{candidate.rank ?? "-"}</span>
          <h3>{profile.full_name || candidate.filename}</h3>
          <p>{profile.current_role || profile.summary || candidate.filename}</p>
        </div>
        <div className="score">{candidate.composite_score.toFixed(1)}</div>
      </div>

      <div className={status === "pass" ? "pass" : status === "review" ? "review" : "fail"}>
        {status === "fail" ? <XCircle size={16} /> : <CheckCircle2 size={16} />}
        {status === "pass" ? "Passes hard requirements" : status === "review" ? "Manual review required" : "Fails hard requirements"}
      </div>
      {profile._extraction_source === "fallback" && (
        <div className="fallbackNotice">
          LLM extraction failed; showing fallback parser result.
          {profile._llm_error ? <span>{profile._llm_error}</span> : null}
        </div>
      )}

      <div className="scoreBars">
        <ScoreBar label="Skills" value={candidate.scores.semantic_skill_match} />
        <ScoreBar label="Experience" value={candidate.scores.experience_relevance} />
        <ScoreBar label="Education" value={candidate.scores.education_fit} />
        <ScoreBar label="Semantic" value={candidate.scores.semantic_profile_match} />
      </div>

      <p className="explanation">{briefSummary(candidate)}</p>
      <div className="chips">
        {skills.map((skill: string) => <span key={skill}>{skill}</span>)}
      </div>
    </article>
  );
}

function CandidateDetail({
  candidate,
  questions,
  loading,
  onBack,
  onSchedule,
  onGenerateQuestions
}: {
  candidate: Candidate;
  questions: string[];
  loading: boolean;
  onBack: () => void;
  onSchedule: () => void;
  onGenerateQuestions: () => void;
}) {
  const profile = candidate.profile || {};
  const scores = candidate.scores || {};
  const strengths = candidateStrengths(candidate);
  const weaknesses = candidateWeaknesses(candidate);
  const skills = Array.isArray(profile.skills) ? profile.skills : [];
  return (
    <section className="detailPanel">
      <button type="button" className="backButton" onClick={onBack}>
        <ArrowLeft size={18} />
        Back to Candidates
      </button>
      <div className="detailHeader">
        <div>
          <span className="rank">#{candidate.rank ?? "-"}</span>
          <h2>{profile.full_name || candidate.filename}</h2>
          <p>{profile.current_role || "Role not extracted"}</p>
        </div>
        <div className="score">{candidate.composite_score.toFixed(1)}</div>
      </div>

      <div className="detailGrid">
        <div>
          <h3>Profile</h3>
          <dl>
            <div><dt>Experience</dt><dd>{scores.candidate_years_experience ?? profile.years_experience ?? 0} years</dd></div>
            <div><dt>Education</dt><dd>{formatEducation(profile.education)}</dd></div>
            <div><dt>Status</dt><dd>{String(scores.status || "pass")}</dd></div>
          </dl>
        </div>
      <div>
        <h3>Score Breakdown</h3>
        <ScoreBar label="Technical" value={scores.technical_skill_score} />
        <ScoreBar label="Experience" value={scores.experience_relevance} />
        <ScoreBar label="Education" value={scores.education_fit} />
        <ScoreBar label="Semantic" value={scores.semantic_profile_match} />
      </div>
      </div>

      <div className="detailColumns">
        <div>
          <h3>Strengths</h3>
          <ul>
            {strengths.map((item) => <li key={item}>{item}</li>)}
          </ul>
        </div>
        <div>
          <h3>Weaknesses</h3>
          <ul>
            {weaknesses.map((item) => <li key={item}>{item}</li>)}
          </ul>
        </div>
      </div>

      <div>
        <h3>Detailed Explanation</h3>
        <p className="detailText">{candidate.explanation}</p>
      </div>

      <div>
        <h3>Skills</h3>
        <div className="chips">
          {skills.map((skill: string) => <span key={skill}>{skill}</span>)}
        </div>
      </div>

      {!!scores.evidence_paths?.length && (
        <div>
          <h3>Evidence Paths</h3>
          <ul className="evidenceList">
            {scores.evidence_paths.slice(0, 8).map((item: Record<string, string>) => (
              <li key={`${item.requirement}-${item.matched_by}`}>
                <strong>{item.requirement}</strong> matched by {item.matched_by} <span>{item.match_type}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div>
        <div className="detailActions">
          <button type="button" className="largeActionButton" onClick={onGenerateQuestions} disabled={loading}>
            <MessageCircle size={20} />
            {loading ? "Generating..." : "Generate Interview Questions"}
          </button>
          <button type="button" className="largeActionButton scheduleAction" onClick={onSchedule}>
            <CalendarClock size={20} />
            Schedule Interview
          </button>
        </div>
        <h3>Interview Questions</h3>
        {questions.length ? (
          <ol className="questionList">
            {questions.map((question) => <li key={question}>{question}</li>)}
          </ol>
        ) : (
          <p className="muted">Generate questions to clarify gaps, missing evidence, and role-critical experience.</p>
        )}
      </div>
    </section>
  );
}

function ScheduleInterviewView({
  candidate,
  inviteResult,
  loading,
  onBack,
  onInvite
}: {
  candidate: Candidate;
  inviteResult: { channel: string; contact: string | null; scheduled_at: string; message: string } | null;
  loading: boolean;
  onBack: () => void;
  onInvite: (channel: string, scheduledAt: string) => void;
}) {
  const profile = candidate.profile || {};
  const email = profile.email || "";
  const phone = profile.phone || "";
  const defaultChannel = phone ? "whatsapp" : "email";
  const [channel, setChannel] = useState(defaultChannel);
  const [scheduledAt, setScheduledAt] = useState("");
  const selectedContact = channel === "whatsapp" ? phone : email;

  return (
    <section className="detailPanel">
      <button type="button" className="backButton" onClick={onBack}>
        <ArrowLeft size={18} />
        Back to Candidate
      </button>
      <div className="detailHeader">
        <div>
          <span className="rank">Interview Scheduling</span>
          <h2>{profile.full_name || candidate.filename}</h2>
          <p>{profile.current_role || "Role not extracted"}</p>
        </div>
        <CalendarClock size={42} />
      </div>

      <div className="detailGrid">
        <div>
          <h3>Contact</h3>
          <p className="helperText">The interview invitation message is generated by AI and should be reviewed before sending.</p>
          <div className="contactOptions">
            <button type="button" className={channel === "whatsapp" ? "contactOption active" : "contactOption"} onClick={() => setChannel("whatsapp")} disabled={!phone}>
              <MessageCircle size={18} />
              WhatsApp
              <span>{phone || "No phone extracted"}</span>
            </button>
            <button type="button" className={channel === "email" ? "contactOption active" : "contactOption"} onClick={() => setChannel("email")} disabled={!email}>
              <Mail size={18} />
              Gmail
              <span>{email || "No email extracted"}</span>
            </button>
          </div>
        </div>
        <div>
          <h3>Schedule</h3>
          <label>
            Interview date and time
            <input type="datetime-local" value={scheduledAt} onChange={(event) => setScheduledAt(event.target.value)} />
          </label>
          <button
            type="button"
            className="largeActionButton scheduleAction fullWidth"
            disabled={!selectedContact || !scheduledAt || loading}
            onClick={() => onInvite(channel, scheduledAt)}
          >
            <CalendarClock size={20} />
            {loading ? "Generating Invite..." : "Invite to Interview"}
          </button>
        </div>
      </div>

      {inviteResult && (
        <div>
          <h3>Generated {inviteResult.channel === "whatsapp" ? "WhatsApp" : "Email"} Message</h3>
          <pre className="inviteMessage">{inviteResult.message}</pre>
        </div>
      )}
    </section>
  );
}

function ScoreBar({ label, value = 0 }: { label: string; value?: number }) {
  return (
    <div className="barRow">
      <span>{label}</span>
      <div className="bar"><i style={{ width: `${Math.max(0, Math.min(100, value))}%` }} /></div>
      <strong>{Math.round(value)}</strong>
    </div>
  );
}

function briefSummary(candidate: Candidate) {
  const profile = candidate.profile || {};
  const scores = candidate.scores || {};
  const years = scores.candidate_years_experience ?? profile.years_experience;
  const missing = Array.isArray(scores.missing_required_technical_skills) ? scores.missing_required_technical_skills.slice(0, 2) : [];
  const parts = [];
  if (years) parts.push(`${years} years relevant experience`);
  if (scores.technical_skill_score) parts.push(`technical fit ${Math.round(scores.technical_skill_score)}`);
  if (missing.length) parts.push(`missing ${missing.join(", ")}`);
  return parts.join(" · ") || candidate.explanation.slice(0, 140);
}

function candidateStrengths(candidate: Candidate) {
  const profile = candidate.profile || {};
  const scores = candidate.scores || {};
  const strengths = [];
  if ((scores.technical_skill_score || 0) >= 70) strengths.push("Strong technical tool alignment.");
  if ((scores.experience_relevance || 0) >= 75) strengths.push("Relevant experience meets or exceeds role needs.");
  if ((scores.education_fit || 0) >= 70) strengths.push("Education aligns with the vacancy.");
  const skills = Array.isArray(profile.skills) ? profile.skills.slice(0, 4).join(", ") : "";
  if (skills) strengths.push(`Relevant skills: ${skills}.`);
  return strengths.length ? strengths : ["Some relevant profile evidence was found."];
}

function candidateWeaknesses(candidate: Candidate) {
  const scores = candidate.scores || {};
  const weaknesses = [];
  const missingTechnical = Array.isArray(scores.missing_required_technical_skills) ? scores.missing_required_technical_skills : [];
  const missingNonTechnical = Array.isArray(scores.missing_required_non_technical_skills) ? scores.missing_required_non_technical_skills : [];
  if (missingTechnical.length) weaknesses.push(`Missing technical evidence: ${missingTechnical.join(", ")}.`);
  if (missingNonTechnical.length) weaknesses.push(`Missing non-technical evidence: ${missingNonTechnical.join(", ")}.`);
  if ((scores.experience_relevance || 0) < 60) weaknesses.push("Experience relevance is limited.");
  return weaknesses.length ? weaknesses : ["No major weakness detected from extracted evidence."];
}

function formatEducation(education: unknown) {
  if (!Array.isArray(education) || !education.length) return "Not extracted";
  return education.map((item) => {
    if (typeof item === "string") return item;
    if (item && typeof item === "object") {
      const record = item as Record<string, string>;
      return [record.degree, record.institution].filter(Boolean).join(" / ");
    }
    return String(item);
  }).join("; ");
}

const sampleDescription = `We are hiring a QC Engineer for a manufacturing plant.

Responsibilities:
- Lead product inspection and quality improvement projects
- Maintain ISO 9001 documentation and audit readiness
- Analyze production defects using SPC, FMEA, and root cause analysis
- Coordinate with production supervisors and maintenance teams

Requirements:
- Minimum 3 years experience in manufacturing quality control
- Strong knowledge of ISO 9001, SPC, FMEA, and Excel reporting
- Bachelor degree in Engineering is preferred
- Six Sigma certification is a plus`;

createRoot(document.getElementById("root")!).render(<App />);
