const failedA = {
  job_id: "730517c4-2dd7-48fe-be0f-74a63fa2b89a",
  status: "failed",
  kernel_ref: "owner/same-notebook",
  stop_details: { reason: "relay_failed", source: "relay", confidence: "unknown" },
};
const failedB = { ...failedA, job_id: "78ec88a9-38d9-4535-9cba-9a752b8fde19" };

function installDrawerDom(createFakeDom) {
  const dom = createFakeDom();
  dom.doc.addEventListener ||= () => {};
  dom.doc.removeEventListener ||= () => {};
  dom.doc.querySelector ||= () => null;
  dom.qs("jobDrawer").querySelectorAll = () => [];
  return dom;
}

function jobRequests(assert, jobs) {
  const expected = [];
  return {
    api: async (url) => {
      if (url === "/v1/jobs/summary") return { total: jobs.length };
      if (url.startsWith("/v1/jobs?")) return jobs;
      const request = expected.shift();
      assert.equal(url, `/v1/jobs/${request?.jobId}`);
      request.started();
      return request.result;
    },
    expect(job) {
      let started;
      let resolve;
      let reject;
      const requested = new Promise((done) => { started = done; });
      const result = new Promise((done, fail) => { resolve = done; reject = fail; });
      expected.push({ jobId: job.job_id, started, result });
      return { requested, respond: (data = job) => resolve(data), reject };
    },
  };
}

module.exports = ({ test, assert, importJs, createFakeDom }) => {
  test("latest task selection controls drawer content and ignores responses after close or navigation", async () => {
    const { createRuntimeView } = await importJs("views/runtime.js");
    const dom = installDrawerDom(createFakeDom);
    const jobs = jobRequests(assert, [failedA, failedB]);
    const view = createRuntimeView({ api: jobs.api });
    try {
      const a = jobs.expect(failedA);
      const openingA = view.loadJobDetail(failedA.job_id);
      const b = jobs.expect(failedB);
      const openingB = view.loadJobDetail(failedB.job_id);

      // A list refresh must not invalidate a newer explicit selection.
      await view.loadJobs();
      b.respond();
      await openingB;
      a.respond();
      await openingA;
      assert.equal(view.state.selectedJobId, failedB.job_id);
      assert.match(dom.qs("drawerBody").innerHTML, new RegExp(`data-job-delete="${failedB.job_id}"`));
      assert.doesNotMatch(dom.qs("drawerBody").innerHTML, new RegExp(`data-job-delete="${failedA.job_id}"`));
      assert.equal(view.state.drawerOpen, true);

      const pollB = jobs.expect(failedB);
      const refreshing = view.loadJobs();
      await pollB.requested;
      const newA = jobs.expect(failedA);
      const reopening = view.loadJobDetail(failedA.job_id);
      newA.respond();
      await reopening;
      pollB.reject(Object.assign(new Error("job not found"), { status: 404 }));
      await refreshing;
      assert.equal(view.state.lastDetailJob.job_id, failedA.job_id);

      const pollA = jobs.expect(failedA);
      const finalRefresh = view.loadJobs();
      await pollA.requested;
      view.closeDrawer();
      pollA.respond();
      await finalRefresh;
      assert.equal(view.state.drawerOpen, false);
      assert.equal(view.state.lastDetailJob, null);
      assert.equal(dom.qs("jobDrawer").inert, true);

      const pending = jobs.expect(failedB);
      const opening = view.loadJobDetail(failedB.job_id);
      view.leave();
      pending.respond();
      await opening;
      assert.equal(view.state.drawerOpen, false);
      assert.equal(view.state.selectedJobId, "");
    } finally {
      view.closeDrawer();
      dom.restore();
    }
  });

  test("an open task refreshes after leaving the filtered list, and its current 404 closes the drawer", async () => {
    const { createRuntimeView } = await importJs("views/runtime.js");
    const dom = installDrawerDom(createFakeDom);
    const running = { job_id: "selected-run", kernel_ref: "owner/notebook", status: "waiting_kernel" };
    const listed = [running];
    const jobs = jobRequests(assert, listed);
    const notifications = [];
    const view = createRuntimeView({ api: jobs.api, toast: (message) => notifications.push(message) });

    try {
      dom.qs("statusSelect").value = "in_progress";
      await view.loadJobs();
      assert.match(dom.qs("jobsBody").innerHTML, /data-job-detail="selected-run"/);
      const initial = jobs.expect(running);
      const opening = view.loadJobDetail(running.job_id);
      initial.respond();
      await opening;
      assert.match(dom.qs("drawerBody").innerHTML, /data-job-cancel="selected-run"/);

      listed.length = 0;
      const poll = jobs.expect(running);
      const refreshing = view.loadJobs();
      await poll.requested;
      poll.respond({ ...running, status: "complete", can_download: true, artifact_size: 32 });
      await refreshing;
      assert.doesNotMatch(dom.qs("jobsBody").innerHTML, /data-job-detail="selected-run"/);
      assert.equal(view.state.drawerOpen, true);
      assert.equal(view.state.lastDetailJob.status, "complete");
      assert.match(dom.qs("drawerSubtitle").innerHTML, /已完成/);
      assert.doesNotMatch(dom.qs("drawerBody").innerHTML, /data-job-cancel/);
      assert.match(dom.qs("drawerBody").innerHTML, /data-job-download="selected-run"/);

      const missing = jobs.expect(running);
      const refreshingMissing = view.loadJobs();
      await missing.requested;
      missing.reject(Object.assign(new Error("job not found"), { status: 404 }));
      await refreshingMissing;
      assert.equal(view.state.drawerOpen, false);
      assert.equal(dom.qs("jobDrawer").inert, true);
      assert.match(notifications.at(-1), /任务不存在/);
    } finally {
      view.closeDrawer();
      dom.restore();
    }
  });

  test("same-task refresh preserves open diagnostics, JSON, and scroll; changed task starts at the top", async () => {
    const { createRuntimeView } = await importJs("views/runtime.js");
    const dom = installDrawerDom(createFakeDom);
    const jobs = jobRequests(assert, [failedA, failedB]);
    const view = createRuntimeView({ api: jobs.api });
    const body = dom.qs("drawerBody");
    const diagnostics = "#detailStop details";
    const raw = "#detailRaw";
    const logs = "#detailLogs";
    const rawCode = "#jobDetail";
    let children;
    Object.defineProperty(body, "innerHTML", {
      set(html) {
        children = new Map([
          [raw, { open: false }],
          [logs, { scrollTop: 0, scrollLeft: 0 }],
          [rawCode, { scrollTop: 0, scrollLeft: 0 }],
        ]);
        if (html.includes("<summary>诊断详情</summary>")) children.set(diagnostics, { open: false });
        body.scrollTop = 0;
      },
    });
    body.querySelector = (selector) => children?.get(selector);
    try {
      const a = jobs.expect(failedA);
      const opening = view.loadJobDetail(failedA.job_id);
      a.respond();
      await opening;
      body.querySelector(diagnostics).open = true;
      body.querySelector(raw).open = true;
      body.scrollTop = 230;
      body.querySelector(logs).scrollTop = 80;
      body.querySelector(rawCode).scrollTop = 115;

      const poll = jobs.expect(failedA);
      const refreshing = view.loadJobs();
      await poll.requested;
      poll.respond({ ...failedA, updated_at: 1791336000 });
      await refreshing;
      assert.equal(body.querySelector(diagnostics).open, true);
      assert.equal(body.querySelector(raw).open, true);
      assert.equal(body.scrollTop, 230);
      assert.equal(body.querySelector(logs).scrollTop, 80);
      assert.equal(body.querySelector(rawCode).scrollTop, 115);

      const b = jobs.expect(failedB);
      const changing = view.loadJobDetail(failedB.job_id);
      b.respond();
      await changing;
      assert.equal(body.querySelector(diagnostics).open, false);
      assert.equal(body.querySelector(raw).open, false);
      assert.equal(body.scrollTop, 0);
    } finally {
      view.closeDrawer();
      dom.restore();
    }
  });

  test("running and deletable rows have native details buttons, and deletion confirms a full run ID", async () => {
    const { createRuntimeView } = await importJs("views/runtime.js");
    const dom = createFakeDom();
    const jobs = [failedA, failedB, { job_id: "running", status: "waiting_kernel" }];
    let confirmation;
    const view = createRuntimeView({
      api: jobRequests(assert, jobs).api,
      confirm: async (options) => { confirmation = options; return false; },
    });
    try {
      await view.loadJobs();
      const rows = dom.qs("jobsBody").innerHTML;
      for (const { job_id } of jobs) {
        assert.match(rows, new RegExp(`<button [^>]*type="button" data-job-detail="${job_id}"`));
      }
      await view.deleteJob(failedB.job_id);
      assert.match(confirmation.description, /owner\/same-notebook/);
      assert.match(confirmation.description, new RegExp(failedB.job_id));
      assert.doesNotMatch(confirmation.description, new RegExp(failedA.job_id));
    } finally {
      dom.restore();
    }
  });

  test("same display names stay literal in the task table, detail and selected deletion", async () => {
    const { createRuntimeView } = await importJs("views/runtime.js");
    const dom = installDrawerDom(createFakeDom);
    const name = 'N4 表面划痕 <A> & "B"';
    const jobs = [{ ...failedA, display_name: name }, { ...failedB, display_name: name }];
    const requests = jobRequests(assert, jobs);
    const deletions = [];
    const searchUrls = [];
    let confirmation;
    const view = createRuntimeView({
      api: async (url, options) => {
        if (options?.method === "DELETE") {
          deletions.push(url);
          jobs.splice(jobs.findIndex((job) => url.endsWith(job.job_id)), 1);
          return;
        }
        if (url.startsWith("/v1/jobs?")) searchUrls.push(url);
        return requests.api(url);
      },
      confirm: async (options) => { confirmation = options; return true; },
      toast: () => {},
    });
    try {
      dom.qs("jobSearch").value = "划痕";
      await view.loadJobs();
      assert.equal(new URL(searchUrls[0], "https://relay.example").searchParams.get("q"), "划痕");
      const rows = dom.qs("jobsBody").innerHTML;
      assert.equal((rows.match(/>N4 表面划痕 &lt;A&gt; &amp; &quot;B&quot;<\/button>/g) || []).length, 2);
      assert.doesNotMatch(rows, /<A>/);

      const detail = requests.expect(jobs[1]);
      const opening = view.loadJobDetail(failedB.job_id);
      await detail.requested;
      detail.respond();
      await opening;
      assert.equal(dom.qs("drawerTitle").textContent, name);
      assert.match(dom.qs("drawerBody").innerHTML, /owner\/same-notebook/);
      await view.deleteJob(failedB.job_id);
      assert.ok(confirmation.description.includes(name));
      assert.ok(confirmation.description.includes(failedB.job_id));
      assert.ok(!confirmation.description.includes(failedA.job_id));
      assert.deepEqual(deletions, [`/v1/jobs/${failedB.job_id}`]);
      assert.deepEqual(view.state.jobsCache.map((job) => job.job_id), [failedA.job_id]);
    } finally {
      dom.restore();
    }
  });
};
