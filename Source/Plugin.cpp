#include <JuceHeader.h>
#include <BinaryData.h>
using juce::var;
constexpr int TS = 2048;

#define PARAMS X(l1,.8f) X(l2,0) X(l3,0) X(l4,0) X(det,12) X(den,1) X(wide,.6f) X(pan,0) X(fin,0) X(glide,0) \
 X(t1,0) X(c1,1800) X(q1,8) X(t2,1) X(c2,3000) X(q2,6) X(kt,.3f) X(bal,0) X(ser,0) \
 X(ea,.005f) X(ed,.12f) X(es,.4f) X(est,.3f) X(esl,.3f) X(er,.05f) X(ma,.005f) X(md,.12f) X(ms,.4f) X(mst,.3f) X(msl,.3f) X(mr,.05f) \
 X(amt,2500) X(vel,.8f) X(bpm,150) X(div,4) X(len,.6f) X(sw,0) X(lr,4) X(ld,0) X(lt,0) \
 X(sh,.15f) X(phm,0) X(phr,.4f) X(cr,.8f) X(cd,.4f) X(cw,0) X(dt,.24f) X(fb,.35f) X(lc,200) X(hc,7000) X(dw,.15f) X(rs,1.5f) X(rw,.12f) \
 X(xc,.4f) X(frq,2500) X(eq,1) X(lev,0) X(vol,.6f) X(gz,.35f) X(gc,3) X(gp,12) X(gr,.5f) X(pb,0) X(dp,.5f) X(gw,0) X(vr,.4f)

struct State {
  #define X(n,d) float n = d;
  PARAMS
  #undef X
  float note[4]{}, fine[4]{}, fm[4]{}, ratio[4]{2,2,2,2};
  int steps[16]{0,0,12,0,3,0,7,0,0,0,12,0,10,7,3,0}, gates[16]{1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
  float table[4][TS]{};
  int scale[12]{0,1,3,5,7,8,10}, ns = 7;
  int root = 40; bool play = false, glitch = false, moon = false;

  static float harm(int w, int h) {
    const float n = float(h), odd = float(h % 2) / n;
    switch (w) {
      case 0: return 1 / n;
      case 1: return odd;
      case 2: return (h % 3 ? .3f : 1.4f) / n;
      case 3: return odd / n;
      case 4: return h > 4 && h < 12 ? .35f : (h == 1 ? 1.f : 0.f);
      case 5: return 1 / (n * n) + (h % 7 == 0 ? .3f : 0.f);
      case 6: return h < 4 ? .8f : .15f / n;
      default: return h == 1 ? 1.f : 0.f;
    }
  }
  void makeTable(int o, int w, float ph, float mix) {
    float peak = 1.0e-6f;
    for (int i = 0; i < TS; ++i) {
      float y = 0;
      for (int h = 1; h < 33; ++h) {
        const float base = harm(w, h), alt = harm((w + 1) % 8, h);
        y += (base + (alt - base) * mix) * std::sin(juce::MathConstants<float>::twoPi * (h * float(i) / TS + ph * h));
      }
      table[o][i] = y; peak = std::max(peak, std::abs(y));
    }
    for (auto& s : table[o]) s /= peak;
  }
  State() { for (int o = 0; o < 4; ++o) makeTable(o, 0, 0, 0); }
  void read(const var& v) {
    const var p = v["p"];
    auto get = [&p](const juce::String& k, float d) { const var x = p[juce::Identifier(k)]; return x.isVoid() ? d : (float) x; };
    #define X(n,d) n = get(#n, d);
    PARAMS
    #undef X
    for (int o = 0; o < 4; ++o) {
      const juce::String n(o + 1);
      note[o] = get("n" + n, 0); fine[o] = get("f" + n, 0); fm[o] = get("a" + n, 0); ratio[o] = get("b" + n, 2);
      makeTable(o, (int) get("w" + n, 0), get("ph" + n, 0), get("wm" + n, 0));
    }
    for (int i = 0; i < 16; ++i) { steps[i] = (int) v["st"][i]; gates[i] = (int) v["g"][i]; }
    ns = 0;
    if (auto* list = v["sc"].getArray()) for (const auto& x : *list) if (ns < 12) scale[ns++] = (int) x;
    if (ns == 0) { ns = 1; scale[0] = 0; }
    root = (int) v["root"]; play = (bool) v["play"]; glitch = (bool) v["glitch"]; moon = (bool) v["moon"];
  }
};

static float envAt(float x, float a, float d, float s, float st, float sl) {
  if (x < a) return x / a;
  if (x < a + d) return 1 + (s - 1) * (x - a) / d;
  if (x < a + d + st) return s + (sl - s) * (x - a - d) / st;
  return sl;
}

struct Voice {
  bool on = false; int age = 0, dur = 0; float freq = 0, from = 0; int midi = 40;
  double ph[4][5]{}, mod[4]{}; float ic[2][2][2]{}, g[2]{}, fz[2][2][2]{}, fg[2]{};
};

struct Enigma : juce::AudioProcessor {
  Enigma() : AudioProcessor(BusesProperties().withOutput("Out", juce::AudioChannelSet::stereo(), true)) {}
  std::unique_ptr<State> shared = std::make_unique<State>(), s = std::make_unique<State>();
  juce::SpinLock lock; juce::String json;
  Voice voices[64]; juce::Random rnd;
  double sr = 44100, lfo = 0, phl = 0, cho = 0; float lastFreq = 0, rate = 1;
  int held = 0, midiRoot = 40, step = 0, count = 0, wr = 0;
  std::atomic<int> current { -1 }; float scope[512]{}; int sw = 0;
  std::vector<float> dl[2], ch[2]; int dpos = 0, cpos = 0;
  float apx[2][4]{}, apy[2][4]{}, lp[2]{}, hpz[2]{}, dtSmooth = .24f;
  juce::Reverb verb; juce::dsp::Compressor<float> comp; juce::IIRFilter eqf[2];

  void apply(const var& v) {
    auto n = std::make_unique<State>(); n->read(v);
    const juce::SpinLock::ScopedLockType l(lock);
    *shared = *n; json = juce::JSON::toString(v, true);
  }
  void prepareToPlay(double rateIn, int block) override {
    sr = rateIn;
    for (int c = 0; c < 2; ++c) { dl[c].assign(size_t(sr), 0.f); ch[c].assign(size_t(sr / 10), 0.f); eqf[c].reset(); }
    verb.setSampleRate(sr); comp.prepare({ sr, (juce::uint32) block, 2 }); comp.setAttack(5); comp.setRelease(80);
    for (auto& v : voices) v.on = false;
    dpos = cpos = count = step = held = 0;
  }
  void releaseResources() override {}

  int snap(int n) const {
    for (int k = 0; k < 12; ++k, --n)
      for (int i = 0; i < s->ns; ++i) if (((n % 12) + 12) % 12 == s->scale[i]) return n;
    return n;
  }
  void hit(int delay, int semi, int dur) {
    Voice* v = &voices[0];
    for (auto& c : voices) { if (!c.on) { v = &c; break; } if (c.age > v->age) v = &c; }
    *v = Voice(); v->on = true; v->age = -delay; v->dur = std::max(1, dur);
    v->midi = (held > 0 ? midiRoot : s->root) + snap(semi);
    v->freq = 440.f * std::pow(2.f, (v->midi + s->pb - 69) / 12.f);
    v->from = (s->glide > 0 && lastFreq > 0) ? lastFreq : v->freq; lastFreq = v->freq;
  }
  void nextStep(double bpm) {
    const int i = step % 16; const double d = sr * 60.0 / bpm / std::max(1.f, s->div);
    count = int(d * (i % 2 ? 1 - s->sw : 1 + s->sw)); current = i; rate = 1;
    int n = 0, j = 0;
    if (s->moon) {
      if (i == 2) n = 2; if (i == 6 || i == 7) { n = 3; j = 12; } if (i == 10) { n = 2; j = -12; }
      if (i == 11) { n = 4; j = -12; } if (i == 14) { n = 4; j = 7; } if (i == 15) { n = 6; j = 12; }
    }
    const bool rolled = n > 0;
    if (!rolled && s->gates[i] && s->glitch && rnd.nextFloat() < s->gz) {
      n = 2 + rnd.nextInt(std::max(1, int(s->gc) - 1)); j = juce::roundToInt((rnd.nextFloat() * 2 - 1) * s->gp);
      rate = 1 + rnd.nextFloat() * s->gr * 5;
    }
    if (n > 1)
      for (int r = 0; r < n; ++r)
        hit(int(r * d / n), s->steps[i] + (rolled && i > 13 ? j * r / (n - 1) : (r % 2 ? j : 0)), int(d / n * .55));
    else if (s->gates[i]) hit(0, s->steps[i], int(d * s->len));
    ++step;
  }

  void render(Voice& v, float& L, float& R, float lf) {
    if (v.age < 0) { ++v.age; return; }
    const float t = float(v.age / sr), dur = float(v.dur / sr);
    float amp, fe;
    if (t < dur) {
      amp = envAt(t, s->ea, s->ed, s->es, s->est, s->esl);
      fe = envAt(t, s->ma, s->md, s->ms, s->mst, s->msl);
    } else {
      const float a = 1 - (t - dur) / std::max(.001f, s->er), m = 1 - (t - dur) / std::max(.001f, s->mr);
      if (a <= 0) { v.on = false; return; }
      amp = a * envAt(dur, s->ea, s->ed, s->es, s->est, s->esl);
      fe = std::max(0.f, m) * envAt(dur, s->ma, s->md, s->ms, s->mst, s->msl);
    }
    const float depth = s->ld * lf; const int target = int(s->lt);
    float f = v.freq;
    if (t < s->glide) f = v.from * std::pow(v.freq / v.from, t / s->glide);
    if (target == 1) f *= std::pow(2.f, depth);
    const int uni = juce::jlimit(1, 5, int(s->den));
    float x[2] { 0, 0 };
    for (int o = 0; o < 4; ++o) {
      const float level = o == 0 ? s->l1 : o == 1 ? s->l2 : o == 2 ? s->l3 : s->l4;
      if (level < .01f) continue;
      const float base = f * std::pow(2.f, s->note[o] / 12.f);
      float fm = 0;
      if (s->fm[o] > 0) {
        fm = std::sin(float(v.mod[o]) * juce::MathConstants<float>::twoPi) * s->fm[o] * s->dp * base * 8;
        v.mod[o] += base * s->ratio[o] / sr; v.mod[o] -= std::floor(v.mod[o]);
      }
      for (int u = 0; u < uni; ++u) {
        const float off = uni > 1 ? u * 2.f / (uni - 1) - 1 : 0;
        double& p = v.ph[o][u];
        const float y = s->table[o][int(p * TS) & (TS - 1)] * level / std::sqrt(float(uni));
        p += (base * std::pow(2.f, (s->fine[o] + off * s->det) / 1200.f) + fm) / sr; p -= std::floor(p);
        x[0] += y * std::sqrt((1 - off * s->wide) * .5f); x[1] += y * std::sqrt((1 + off * s->wide) * .5f);
      }
    }
    if ((v.age & 15) == 0)
      for (int i = 0; i < 2; ++i) {
        float c = (i ? s->c2 : s->c1) * std::pow(2.f, (v.midi - 48) / 12.f * s->kt) + fe * s->amt * s->vel;
        if (target == 0) c *= std::pow(2.f, depth * 3);
        v.g[i] = std::tan(juce::MathConstants<float>::pi * juce::jlimit(30.f, float(sr * .42), c) / float(sr));
      }
    const float boost = std::pow(10.f, s->gw * s->dp * 30 / 40), fk = 1 / (4 * boost);
    if (s->gw > 0 && (v.age & 15) == 0)
      for (int i = 0; i < 2; ++i) {
        const float a = (i ? 2200.f : 300.f) * (1 + s->vr), b = (i ? 900.f : 750.f) * (1 + s->vr * .5f);
        const float fr = a * std::pow(b / a, std::min(1.f, t / std::max(.001f, dur))) * std::pow(2.f, lf * s->vr * (i ? -700 : 700) / 1200.f);
        v.fg[i] = std::tan(juce::MathConstants<float>::pi * juce::jlimit(30.f, float(sr * .42), fr) / float(sr));
      }
    for (int c = 0; c < 2; ++c) {
      auto svf = [&](int i, float in) {
        const float g = v.g[i], k = 1.f / (.7f + (i ? s->q2 : s->q1) * .6f);
        float* z = v.ic[i][c];
        const float hp = (in - (k + g) * z[0] - z[1]) / (1 + g * (g + k));
        const float bp = g * hp + z[0], low = g * bp + z[1];
        z[0] = g * hp + bp; z[1] = g * bp + low;
        const int type = int(i ? s->t2 : s->t1);
        return type == 0 ? low : type == 1 ? bp : type == 2 ? hp : low + hp;
      };
      float y;
      if (s->ser > .5f) y = svf(1, svf(0, x[c]));
      else y = svf(0, x[c] * (1 - s->fin * .8f)) * (1 - s->bal) + svf(1, x[c] * (.2f + s->fin * .8f)) * s->bal;
      if (s->gw > 0) {
        for (int i = 0; i < 2; ++i) {
          const float g = v.fg[i];
          float* z = v.fz[i][c];
          const float hp = (y - (fk + g) * z[0] - z[1]) / (1 + g * (g + fk));
          const float bp = g * hp + z[0], low = g * bp + z[1];
          z[0] = g * hp + bp; z[1] = g * bp + low;
          y += fk * (boost * boost - 1) * bp;
        }
        y /= 1 + s->gw * s->dp * 3;
      }
      float pan = juce::jlimit(-1.f, 1.f, s->pan + (target == 2 ? depth : 0));
      y *= amp * .3f * (c ? std::min(1.f, 1 + pan) : std::min(1.f, 1 - pan));
      if (target == 3) y *= juce::jmax(0.f, 1 + depth * .8f);
      (c ? R : L) += y;
    }
    ++v.age;
  }

  void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override {
    juce::ScopedNoDenormals noDenormals;
    { const juce::SpinLock::ScopedTryLockType l(lock); if (l.isLocked()) *s = *shared; }
    const bool was = held > 0 || s->play;
    for (const auto meta : midi) {
      const auto m = meta.getMessage();
      if (m.isNoteOn()) { if (held++ == 0) { step = 0; count = 0; } midiRoot = m.getNoteNumber(); }
      else if (m.isNoteOff()) held = std::max(0, held - 1);
      else if (m.isAllNotesOff() || m.isAllSoundOff()) held = 0;
    }
    const bool playing = held > 0 || s->play;
    if (playing && !was) { step = 0; count = 0; }
    double bpm = s->bpm;
    if (auto* head = getPlayHead())
      if (auto pos = head->getPosition())
        if (pos->getIsPlaying() && pos->getBpm()) bpm = *pos->getBpm();
    if (!playing) current = -1;

    buffer.clear();
    auto* outL = buffer.getWritePointer(0); auto* outR = buffer.getWritePointer(1);
    const int n = buffer.getNumSamples();
    for (int c = 0; c < 2; ++c)
      eqf[c].setCoefficients(juce::IIRCoefficients::makePeakFilter(sr, s->frq, s->eq, juce::Decibels::decibelsToGain(s->lev)));
    comp.setThreshold(-s->xc * 36); comp.setRatio(4);
    const float drive = 1 + s->sh * 25;
    for (int i = 0; i < n; ++i) {
      if (playing && --count <= 0) nextStep(bpm);
      lfo += s->lr * rate / sr; lfo -= std::floor(lfo);
      phl += s->phr / sr; phl -= std::floor(phl);
      cho += s->cr / sr; cho -= std::floor(cho);
      const float two = juce::MathConstants<float>::twoPi, lf = std::sin(float(lfo) * two);
      float x[2] { 0, 0 };
      for (auto& v : voices) if (v.on) render(v, x[0], x[1], lf);
      dtSmooth += (s->dt - dtSmooth) * .001f;
      const float throwWet = s->moon && current == 11 ? .6f : s->dw;
      const float fc = 900 + 700 * std::sin(float(phl) * two);
      const float tn = std::tan(juce::MathConstants<float>::pi * fc / float(sr)), a = (tn - 1) / (tn + 1);
      for (int c = 0; c < 2; ++c) {
        const float y = std::tanh(x[c] * drive) / std::tanh(drive);
        float ap = y;
        for (int k = 0; k < 4; ++k) { const float o = a * ap + apx[c][k] - a * apy[c][k]; apx[c][k] = ap; apy[c][k] = o; ap = o; }
        const float dry = y + ap * s->phm;
        const int csize = int(ch[c].size());
        ch[c][size_t(cpos)] = dry;
        const float cdel = float(sr) * (.018f + s->cd * .008f * std::sin(float(cho) * two + c * 1.6f));
        const float chorus = ch[c][size_t((cpos - int(cdel) + csize) % csize)] * s->cw;
        const int dsize = int(dl[c].size());
        const float tap = dl[c][size_t((dpos - juce::jlimit(1, dsize - 1, int(dtSmooth * sr)) + dsize) % dsize)];
        hpz[c] += (tap - hpz[c]) * (1 - std::exp(-two * s->lc / float(sr)));
        lp[c] += (tap - hpz[c] - lp[c]) * (1 - std::exp(-two * s->hc / float(sr)));
        dl[c][size_t(dpos)] = dry + lp[c] * s->fb;
        x[c] = dry + chorus + lp[c] * throwWet;
      }
      cpos = (cpos + 1) % int(ch[0].size()); dpos = (dpos + 1) % int(dl[0].size());
      outL[i] = x[0]; outR[i] = x[1];
    }
    juce::Reverb::Parameters rp;
    rp.roomSize = juce::jlimit(0.f, .95f, s->rs / 4); rp.damping = .4f; rp.width = 1;
    rp.dryLevel = .5f; rp.wetLevel = s->rw * .33f;
    verb.setParameters(rp); verb.processStereo(outL, outR, n);
    for (int i = 0; i < n; ++i) {
      for (int c = 0; c < 2; ++c) {
        float& o = c ? outR[i] : outL[i];
        o = std::tanh(comp.processSample(c, eqf[c].processSingleSampleRaw(o)) * s->vol * 1.2f);
      }
      if (++sw >= 4) { sw = 0; scope[wr] = outL[i]; wr = (wr + 1) % 512; }
    }
  }

  juce::AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override { return true; }
  const juce::String getName() const override { return "Enigma"; }
  bool acceptsMidi() const override { return true; }
  bool producesMidi() const override { return false; }
  double getTailLengthSeconds() const override { return 4; }
  int getNumPrograms() override { return 1; }
  int getCurrentProgram() override { return 0; }
  void setCurrentProgram(int) override {}
  const juce::String getProgramName(int) override { return {}; }
  void changeProgramName(int, const juce::String&) override {}
  void getStateInformation(juce::MemoryBlock& m) override {
    const juce::SpinLock::ScopedLockType l(lock);
    m.replaceAll(json.toRawUTF8(), json.getNumBytesAsUTF8());
  }
  void setStateInformation(const void* data, int size) override {
    var v = juce::JSON::parse(juce::String::fromUTF8((const char*) data, size));
    if (auto* o = v.getDynamicObject()) { o->setProperty("play", false); apply(v); }
  }
};

struct Editor : juce::AudioProcessorEditor, juce::Timer {
  Enigma& proc; juce::WebBrowserComponent web;
  static juce::WebBrowserComponent::Options options(Enigma& p, Editor* e) {
    using B = juce::WebBrowserComponent;
    return B::Options()
      .withBackend(B::Options::Backend::webview2)
      .withWinWebView2Options(B::Options::WinWebView2().withUserDataFolder(
          juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory).getChildFile("Enigma")))
      .withNativeIntegrationEnabled()
      .withEventListener("state", [&p](const var& v) { p.apply(v); })
      .withEventListener("ready", [&p, e](const var&) {
          juce::String j; { const juce::SpinLock::ScopedLockType l(p.lock); j = p.json; }
          e->web.emitEventIfBrowserIsVisible("restore", var(j));
      })
      .withResourceProvider([](const juce::String&) -> std::optional<B::Resource> {
          auto* d = reinterpret_cast<const std::byte*>(BinaryData::index_html);
          return B::Resource { std::vector<std::byte>(d, d + BinaryData::index_htmlSize), "text/html" };
      });
  }
  explicit Editor(Enigma& p) : AudioProcessorEditor(p), proc(p), web(options(p, this)) {
    addAndMakeVisible(web); setResizable(true, true); setResizeLimits(960, 540, 1920, 1080); setSize(1280, 720);
    web.goToURL(juce::WebBrowserComponent::getResourceProviderRoot()); startTimerHz(30);
  }
  void resized() override { web.setBounds(getLocalBounds()); }
  void timerCallback() override {
    juce::Array<var> wave;
    for (int i = 0; i < 256; ++i) wave.add(proc.scope[(proc.wr + i * 2) % 512]);
    auto* o = new juce::DynamicObject();
    o->setProperty("step", proc.current.load()); o->setProperty("wave", wave);
    web.emitEventIfBrowserIsVisible("tick", var(o));
  }
};
juce::AudioProcessorEditor* Enigma::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Enigma(); }
