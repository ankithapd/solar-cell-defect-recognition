"use client";
import {useEffect, useState} from "react";
import Link from "next/link";
import {
  Alert, Box, Button, Container, FormControl, InputLabel, MenuItem, Paper, Select, Skeleton, Stack,
  Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography,
} from "@mui/material";
import ArrowForwardIcon from "@mui/icons-material/ArrowForward";
import {BarChart} from "@mui/x-charts/BarChart";
import {getResearch, messageOf, percent, variantName, type BootstrapRow, type Metric, type ResearchData, type Variant} from "@/lib/api";
import {comparisonFormulas, comparisonNames, comparisonOrder, directions, includesZero, intervalBound,
  metricNames, metrics, orderedSummary, signedPP, targetPairs, validInterval} from "@/lib/research";

const ink = "#142631";
const muted = "#526772";
const navy = "#122d3a";
const border = "#dce5e9";
const crossColor = "#527b98";
const withinColor = "#176658";
const panel = {p: {xs: 2, sm: 2.5, md: 3}, borderColor: border, borderRadius: "12px", minWidth: 0};
const seeds = [42,123,456,789,1024];

function formatPercent(value: unknown, precision = 2) {
  if (typeof value !== "number" && (typeof value !== "string" || value.trim() === "")) return "—";
  const number = Number(value);
  return Number.isFinite(number) ? percent(number, precision) : "—";
}

function IntervalPlot({rows}: {rows: BootstrapRow[]}) {
  const bound = intervalBound(rows);
  const position = (value: number) => ((value + bound) / (2 * bound)) * 100;
  const ticks = [-bound, -bound / 2, 0, bound / 2, bound];

  return (
    <Box>
      <Stack direction="row" spacing={2} sx={{flexWrap: "wrap", alignItems: "center", mb: 2, rowGap: 0.75}}>
        {[["#176658","Interval excludes zero"],["#768b97","Interval includes zero"]].map(([color,label]) =>
          <Stack key={label} direction="row" spacing={0.75} sx={{alignItems: "center"}}>
            <Box sx={{width: 17, height: 3, bgcolor: color}}/>
            <Typography variant="caption" sx={{color: muted}}>{label}</Typography>
          </Stack>
        )}
      </Stack>
      <Box sx={{display: "grid", gridTemplateColumns: {xs: "1fr", md: "minmax(190px,0.8fr) minmax(180px,1fr) minmax(155px,0.6fr)"}, gap: {xs: 0, md: 2}, alignItems: "center", mb: 1}}>
        <Typography variant="caption" sx={{display: {xs:"none", md:"block"}, color: muted}}>Comparison</Typography>
        <Box sx={{position:"relative", height: 26, mx: {xs: 0.75, md: 0}}}>
          {ticks.map((tick, i) => <Typography variant="caption" key={i} sx={{position:"absolute", left:`${position(tick)}%`, transform:i===0?"none":i===ticks.length-1?"translateX(-100%)":"translateX(-50%)", color:muted, whiteSpace:"nowrap"}}>
            {tick === 0 ? "0" : signedPP(tick, 0).replace(" pp","")}
          </Typography>)}
          <Box sx={{position:"absolute", left:0, right:0, bottom:0, height:1, bgcolor:border}}/>
        </Box>
        <Typography variant="caption" sx={{display:{xs:"none",md:"block"},textAlign:"right",color:muted}}>Estimate / 95% CI (pp)</Typography>
      </Box>
      {rows.map(row => {
        const color = includesZero(row) ? "#768b97" : "#176658";
        return (
          <Box key={row.comparison} sx={{display:"grid",gridTemplateColumns:{xs:"1fr",md:"minmax(190px,0.8fr) minmax(180px,1fr) minmax(155px,0.6fr)"},gap:{xs:0.75,md:2}, alignItems:"center", py:{xs:1.75,md:1.3},borderTop:"1px solid",borderColor:border}}>
            <Box>
              <Typography variant="body2" sx={{fontWeight:600,color:ink}}>{comparisonNames[row.comparison] ?? row.comparison}</Typography>
              <Typography variant="caption" sx={{color:muted}}>{comparisonFormulas[row.comparison] ?? ""}</Typography>
            </Box>
            <Box role="img" aria-label={`${comparisonNames[row.comparison] ?? row.comparison}, estimate ${signedPP(row.estimate)}, 95% confidence interval from ${signedPP(row.ci_lower)} to ${signedPP(row.ci_upper)}, ${includesZero(row) ? "includes" : "excludes"} zero`} sx={{position:"relative", height:36,mx:{xs:0.75,md:0}, bgcolor:"#f4f7f8", borderRadius:1}}>
              {ticks.map((tick,i)=><Box key={i} sx={{position:"absolute",left:`${position(tick)}%`,top:0,bottom:0,width:tick===0?2:1, bgcolor:tick===0?"#879aa4":"#e6ecef",transform:"translateX(-50%)"}}/>)}
              <Box sx={{position:"absolute", top:"50%", left:`${position(row.ci_lower)}%`, width:`${position(row.ci_upper)-position(row.ci_lower)}%`,height:3,bgcolor:color,transform:"translateY(-50%)"}}/>
              {[row.ci_lower,row.ci_upper].map((value,i)=><Box key={i} sx={{position:"absolute",top:"50%",left:`${position(value)}%`,height:12,width:2,bgcolor:color,transform:"translate(-50%,-50%)"}}/>)}
              <Box sx={{position:"absolute",top:"50%",left:`${position(row.estimate)}%`,width:10,height:10,bgcolor:color,border:"1px solid white",borderRadius:"50%",transform:"translate(-50%,-50%)"}}/>
            </Box>
            <Box sx={{textAlign:{xs:"left",md:"right"}}}>
              <Typography variant="body2" sx={{fontWeight:600,color:ink,fontVariantNumeric:"tabular-nums"}}>{signedPP(row.estimate)}</Typography>
              <Typography variant="caption" sx={{color:muted,fontVariantNumeric:"tabular-nums"}}>{signedPP(row.ci_lower)} to {signedPP(row.ci_upper)}</Typography>
              <Typography variant="caption" sx={{display:"block",color:muted}}>{includesZero(row) ? "Includes zero" : "Excludes zero"}</Typography>
            </Box>
          </Box>
        );
      })}
      <Typography variant="caption" sx={{display:"block",color:muted,mt:1.5}}>Difference in percentage points. Dot = point estimate; line = 95% confidence interval; vertical reference = zero.</Typography>
    </Box>
  );
}

export default function ResearchPage() {
  const [data, setData] = useState<ResearchData>();
  const [error,setError] = useState("");
  const [variant,setVariant] = useState<Variant>("main");
  const [metric,setMetric] = useState<Metric>("f1");
  const [seed,setSeed] = useState(42);
  const [loading,setLoading] = useState(true);
  async function load() {
    setLoading(true); setError(""); setData(undefined);
    try {setData(await getResearch());}
    catch (err) {setError(messageOf(err));}
    finally {setLoading(false);}
  }
  useEffect(() => {void load();}, []);
  const rows = orderedSummary((data?.summary ?? []).filter(item => item.variant === variant));
  const pairs = targetPairs(rows, metric);
  const intervals = (data?.bootstrap ?? []).filter(item => item.variant === variant && validInterval(item));
  const visibleIntervals = comparisonOrder.flatMap(comparison => {
    const row = intervals.find(item => item.metric === metric && item.comparison === comparison);
    return row ? [row] : [];
  });
  const bootstrapCounts = [...new Set(visibleIntervals.map(row => row.bootstrap_iterations).filter(Number.isFinite))];
  const runs = (data?.runs ?? []).filter(item => item.variant === variant && Number(item.seed) === seed)
    .sort((a,b) => String(a.experiment).localeCompare(String(b.experiment)));
  const asymmetry = intervals.find(item => item.comparison === "gap_asymmetry" && item.metric === "f1");
  const positiveBoth = (name: Metric) => {
    const comparisons = targetPairs(rows,name);
    return comparisons.length === 2 && comparisons.every(pair => pair.gap > 0);
  };
  const negativeBoth = (name: Metric) => {
    const comparisons = targetPairs(rows,name);
    return comparisons.length === 2 && comparisons.every(pair => pair.gap < 0);
  };
  const showH1 = variant === "main" && positiveBoth("f1") && positiveBoth("auroc") && negativeBoth("recall") && positiveBoth("precision");
  const showH2 = variant === "main" && asymmetry && asymmetry.estimate > 0 && includesZero(asymmetry);

  return (
    <Box sx={{bgcolor:"#f4f7f8", color:ink,minHeight:"calc(100vh - 72px)"}}>
      <Container maxWidth="xl" sx={{py:{xs:3,md:4.5}}}>
        <Stack direction={{xs:"column",md:"row"}} sx={{alignItems:{xs:"flex-start",md:"flex-end"},justifyContent:"space-between",gap:1.5,mb:3}}>
          <Box>
            <Typography component="h1" variant="h2" sx={{fontSize:{xs:32,sm:42},letterSpacing:"-0.035em",mb:0.75}}>Research results</Typography>
            <Typography sx={{color:muted,maxWidth:760,lineHeight:1.55}}>Explore how defect recognition performance changes between solar cell technologies using held-out evaluations across five training seeds.</Typography>
          </Box>
          <Button component={Link} href="/about" endIcon={<ArrowForwardIcon/>} sx={{color:navy,flexShrink:0,px:0,fontSize:14}}>Read the methodology</Button>
        </Stack>

        <Paper variant="outlined" sx={{...panel,mb:2.5,py:{xs:2,sm:2}, px:{xs:2,sm:2.5}}}>
          <Stack direction={{xs:"column",sm:"row"}} sx={{alignItems:{xs:"stretch",sm:"center"},gap:2,justifyContent:"space-between"}}>
            <Stack direction={{xs:"column",sm:"row"}} spacing={1.5}>
              <FormControl size="small" sx={{minWidth:{sm:190}}}>
                <InputLabel id="research-variant">Experiment variant</InputLabel>
                <Select labelId="research-variant" label="Experiment variant" value={variant} onChange={event => setVariant(event.target.value as Variant)}>
                  {Object.entries(variantName).map(([key,label]) => <MenuItem key={key} value={key}>{label}</MenuItem>)}
                </Select>
              </FormControl>
              <FormControl size="small" sx={{minWidth:{sm:150}}}>
                <InputLabel id="research-metric">Display metric</InputLabel>
                <Select labelId="research-metric" label="Display metric" value={metric} onChange={event => setMetric(event.target.value as Metric)}>
                  {metrics.map(key=><MenuItem key={key} value={key}>{metricNames[key]}</MenuItem>)}
                </Select>
              </FormControl>
            </Stack>
            <Typography variant="body2" sx={{color:muted,textAlign:{xs:"left",sm:"right"}}}>E1 / E2: cross-type · E3 / E4: within-type</Typography>
          </Stack>
        </Paper>
        {error && <Alert severity="error" action={<Button color="inherit" size="small" onClick={load}>Retry</Button>}>{error}</Alert>}
        {loading && <Stack spacing={2}><Skeleton variant="rounded" height={360}/><Skeleton variant="rounded" height={200}/></Stack>}
        {!loading && !error && rows.length !== 4 && <Alert severity="warning">The selected variant does not have all four summary rows.</Alert>}
        {!loading && !error && rows.length === 4 && (
          <Stack spacing={2.5}>
            <Paper component="section" aria-labelledby="performance-title" variant="outlined" sx={panel}>
              <Typography component="h2" id="performance-title" variant="h6" sx={{fontSize:21}}>Performance by target technology</Typography>
              <Typography variant="body2" sx={{color:muted,mt:0.5}}>Mean {metricNames[metric]} across the five seeds. Compare models on the same target cell type.</Typography>
              {pairs.length === 2 ? (
                <Box sx={{display:"grid",gridTemplateColumns:{xs:"minmax(0,1fr)",lg:"minmax(0,1.35fr) minmax(0,0.65fr)"},gap:{xs:2,lg:4},alignItems:"center",mt:1.5}}>
                  <Box sx={{minWidth:0}}>
                    <BarChart
                      xAxis={[{scaleType:"band",data:pairs.map(pair=>pair.short)}]}
                      yAxis={[{min:0,max:1,valueFormatter:(value: number)=>percent(value,0)}]}
                      series={[
                        {data:pairs.map(pair=>pair.cross),label:"Cross-type",color:crossColor,valueFormatter:value=>value===null?"–":percent(value,2)},
                        {data:pairs.map(pair=>pair.within),label:"Within-type",color:withinColor,valueFormatter:value=>value===null?"–":percent(value,2)},
                      ]}
                      grid={{horizontal:true}} height={300}
                      margin={{left:54,right:12,top:15,bottom:40}}
                    />
                  </Box>
                  <Box sx={{borderLeft:{lg:"1px solid"},borderColor:{lg:border},pl:{lg:3},minWidth:0}}>
                    <Typography component="h3" variant="body2" sx={{fontWeight:700,color:ink,mb:1}}>Within-type minus cross-type</Typography>
                    <Box sx={{display:"grid",gridTemplateColumns:{xs:"1fr",sm:"repeat(2,minmax(0,1fr))",lg:"1fr"},gap:2}}>
                      {pairs.map(pair=>(
                        <Box key={pair.target} sx={{p:2,bgcolor:"#f4f7f8",borderRadius:1.5,minWidth:0}}>
                          <Typography variant="body2" sx={{fontWeight:600,color:muted}}>{pair.target} target</Typography>
                          <Typography variant="h4" sx={{fontSize:32,mt:0.5,fontVariantNumeric:"tabular-nums",color:ink}}>{signedPP(pair.gap)}</Typography>
                          <Stack direction="row" sx={{mt:1,gap:1.5,justifyContent:"space-between",alignItems:"flex-start"}}>
                            <Box><Typography variant="caption" sx={{color:crossColor}}>Cross-type ({pair.crossId})</Typography><Typography variant="body2" sx={{fontWeight:700}}>{percent(pair.cross,2)}</Typography></Box>
                            <Box><Typography variant="caption" sx={{color:withinColor}}>Within-type ({pair.withinId})</Typography><Typography variant="body2" sx={{fontWeight:700}}>{percent(pair.within,2)}</Typography></Box>
                          </Stack>
                        </Box>
                      ))}
                    </Box>
                    <Typography variant="caption" sx={{display:"block",mt:1,color:muted}}>Positive means the within-type model scores higher; negative means the cross-type model scores higher.</Typography>
                  </Box>
                </Box>
              ) : <Alert severity="warning" sx={{mt:2}}>The selected metric is missing one or more mean values.</Alert>}
            </Paper>

            {(showH1 || showH2) && (
              <Paper component="section" aria-labelledby="conclusion-title" variant="outlined" sx={{...panel,bgcolor:"#eaf3f2",borderColor:"#cddfda"}}>
                <Typography component="h2" id="conclusion-title" variant="h6" sx={{fontSize:20,mb:1.75}}>Hypothesis assessment · Main experiment</Typography>
                <Box sx={{display:"grid",gridTemplateColumns:{xs:"1fr",md:showH1 && showH2?"1fr 1fr":"1fr"},gap:3}}>
                  {showH1 && <Box>
                    <Typography variant="h6" sx={{fontSize:18,color:withinColor}}>H1 — Partially supported</Typography>
                    <Typography variant="body2" sx={{mt:0.6,color:"#3d5a5a"}}>Within-type F1-score and AUROC exceed cross-type scores in both directions. Cross-type recall is higher while precision is lower, so not every metric declines under transfer.</Typography>
                  </Box>}
                  {showH2 && asymmetry && <Box>
                    <Typography variant="h6" sx={{fontSize:18,color:ink}}>H2 — Inconclusive</Typography>
                    <Typography variant="body2" sx={{mt:0.6,color:"#3d5a5a"}}>The F1 gap is smaller for Poly → Mono. The estimated asymmetry is {signedPP(asymmetry.estimate)}, but its 95% CI ({signedPP(asymmetry.ci_lower)} to {signedPP(asymmetry.ci_upper)}) includes zero. A reliable directional advantage is not established.</Typography>
                  </Box>}
                </Box>
              </Paper>
            )}

            <Paper component="section" aria-labelledby="interval-title" variant="outlined" sx={panel}>
              <Typography component="h2" id="interval-title" variant="h6" sx={{fontSize:21}}>Transfer gaps and directional differences</Typography>
              <Typography variant="body2" sx={{color:muted,mt:0.5,mb:2}}>Paired class-stratified bootstrap estimates for {metricNames[metric]}. An interval that includes zero does not establish a nonzero difference.{bootstrapCounts.length === 1 && ` ${bootstrapCounts[0].toLocaleString()} bootstrap iterations per comparison.`}</Typography>
              {visibleIntervals.length ? <IntervalPlot rows={visibleIntervals}/> : <Alert severity="info" sx={{mb:2}}>No saved bootstrap intervals are available for {metricNames[metric]} in the selected variant. Choose recall, F1-score or AUROC to examine available intervals.</Alert>}
              {!!intervals.length && <Box component="details" sx={{mt:2,borderTop:"1px solid",borderColor:border,pt:1.5}}>
                <Typography component="summary" variant="body2" sx={{cursor:"pointer",fontWeight:600,color:navy,width:"fit-content"}}>Show all bootstrap estimates</Typography>
                <TableContainer sx={{mt:1.5}}>
                  <Table size="small" aria-label="All bootstrap estimates" sx={{minWidth:660}}>
                    <TableHead><TableRow><TableCell>Comparison</TableCell><TableCell>Metric</TableCell><TableCell align="right">Estimate</TableCell><TableCell align="right">95% CI</TableCell><TableCell>Includes zero?</TableCell></TableRow></TableHead>
                    <TableBody>{intervals.map(row=><TableRow key={row.comparison+row.metric}><TableCell>{comparisonNames[row.comparison] ?? row.comparison}<Typography variant="caption" sx={{display:"block",color:muted}}>{comparisonFormulas[row.comparison]}</Typography></TableCell><TableCell>{metricNames[row.metric]}</TableCell><TableCell align="right">{signedPP(row.estimate)}</TableCell><TableCell align="right">{signedPP(row.ci_lower)} to {signedPP(row.ci_upper)}</TableCell><TableCell>{includesZero(row)?"Yes":"No"}</TableCell></TableRow>)}</TableBody>
                  </Table>
                </TableContainer>
              </Box>}
              <Typography variant="caption" sx={{display:"block",mt:2,color:muted}}>Intervals condition on the trained models and assume independent sampled cells; module-level dependence may affect uncertainty.</Typography>
            </Paper>

            <Paper component="section" aria-labelledby="summary-title" variant="outlined" sx={panel}>
              <Typography component="h2" id="summary-title" variant="h6" sx={{fontSize:21}}>Experiment summary</Typography>
              <Typography variant="body2" sx={{color:muted,mt:0.5,mb:2}}>Mean ± standard deviation across seeds. Means are percentages; standard deviations are percentage points (pp).</Typography>
              <TableContainer>
                <Table size="small" aria-label="Experiment summary" sx={{minWidth:760}}>
                  <TableHead><TableRow><TableCell>Experiment</TableCell><TableCell>Source → target</TableCell>{metrics.map(key=><TableCell key={key} align="right" sx={key===metric?{bgcolor:"#eaf3f2",color:withinColor}:undefined}>{metricNames[key]}</TableCell>)}</TableRow></TableHead>
                  <TableBody>{rows.map(row=><TableRow key={row.experiment} sx={{"&:last-child td, &:last-child th":{borderBottom:0}}}>
                    <TableCell component="th" scope="row" sx={{fontWeight:700}}>{row.experiment}</TableCell>
                    <TableCell sx={{whiteSpace:"nowrap"}}>{directions[row.experiment]}<Typography variant="caption" sx={{display:"block",color:muted}}>{row.experiment==="E1"||row.experiment==="E2"?"Cross-type":"Within-type"}</Typography></TableCell>
                    {metrics.map(key=><TableCell key={key} align="right" sx={{whiteSpace:"nowrap",fontVariantNumeric:"tabular-nums",bgcolor:key===metric?"#f2f8f5":undefined}}>
                      <Typography variant="body2" sx={{fontWeight:key===metric?700:400}}>{formatPercent(row[`${key}_mean`])}</Typography>
                      <Typography variant="caption" sx={{color:muted}}>± {Number.isFinite(row[`${key}_std`])?(row[`${key}_std`]*100).toFixed(2)+" pp":"—"}</Typography>
                    </TableCell>)}
                  </TableRow>)}</TableBody>
                </Table>
              </TableContainer>
            </Paper>

            <Paper component="section" aria-labelledby="seed-title" variant="outlined" sx={panel}>
              <Stack direction={{xs:"column",sm:"row"}} sx={{gap:2,alignItems:{xs:"stretch",sm:"center"},justifyContent:"space-between",mb:2}}>
                <Box>
                  <Typography component="h2" id="seed-title" variant="h6" sx={{fontSize:21}}>Individual training seed</Typography>
                  <Typography variant="body2" sx={{color:muted,mt:0.5}}>Held-out results and the source-specific decision threshold for one seed.</Typography>
                </Box>
                <FormControl size="small" sx={{minWidth:{sm:150}}}><InputLabel id="run-seed">Random seed</InputLabel><Select labelId="run-seed" label="Random seed" value={seed} onChange={event=>setSeed(Number(event.target.value))}>{seeds.map(number=><MenuItem key={number} value={number}>{number}</MenuItem>)}</Select></FormControl>
              </Stack>
              {runs.length ? <TableContainer>
                <Table size="small" aria-label="Individual seed metrics" sx={{minWidth:750}}>
                  <TableHead><TableRow><TableCell>Experiment</TableCell>{metrics.map(key=><TableCell key={key} align="right" sx={key===metric?{bgcolor:"#eaf3f2",color:withinColor}:undefined}>{metricNames[key]}</TableCell>)}<TableCell align="right">Threshold</TableCell></TableRow></TableHead>
                  <TableBody>{runs.map(row=><TableRow key={String(row.experiment)}><TableCell component="th" scope="row">{row.experiment} · {directions[String(row.experiment)]}</TableCell>{metrics.map(key=><TableCell key={key} align="right" sx={{fontVariantNumeric:"tabular-nums",bgcolor:key===metric?"#f2f8f5":undefined}}>{formatPercent(row[key])}</TableCell>)}<TableCell align="right">{formatPercent(row.threshold)}</TableCell></TableRow>)}</TableBody>
                </Table>
              </TableContainer> : <Alert severity="info">No results are available for this seed and variant.</Alert>}
            </Paper>
            <Typography variant="caption" sx={{color:muted,px:0.5}}>Data source: the local formal evaluation CSV files. The dashboard reads saved results and does not rerun or modify the experiments.</Typography>
          </Stack>
        )}
      </Container>
    </Box>
  );
}
