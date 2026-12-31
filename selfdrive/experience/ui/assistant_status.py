"""Safe, stable JSON and HTML for read-only assistant diagnostics."""
import html
import json

from openpilot.selfdrive.experience.assistant.diagnostics import diagnose_snapshot
from openpilot.selfdrive.experience.ui import TRANSLATIONS


def diagnostic_json(transport_path=None, navigation_path=None, now_ns=None, boot_id=None):
  kwargs={}
  if transport_path is not None:kwargs['transport_path']=transport_path
  if navigation_path is not None:kwargs['navigation_path']=navigation_path
  return json.dumps(diagnose_snapshot(now_ns=now_ns,boot_id=boot_id,**kwargs),
                    ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def render_assistant_status(transport_path=None,navigation_path=None,now_ns=None,boot_id=None):
  kwargs={}
  if transport_path is not None:kwargs['transport_path']=transport_path
  if navigation_path is not None:kwargs['navigation_path']=navigation_path
  state=diagnose_snapshot(now_ns=now_ns,boot_id=boot_id,**kwargs)
  labels={'discovery':'发现','configuration':'配置读取','heartbeat':'心跳传输',
          'status':'OP状态','navigation':'导航TBT','lane':'车道协议'}
  rows=[]
  for group in ('transport','navigation'):
    snapshot=state[group]
    for key,label in labels.items():
      if (group=='navigation') != (key=='navigation'):continue
      row=snapshot.get('layers',{}).get(key)
      if row is None:
        row={'transport':'unseen','reason':snapshot['reason'],'source_valid':False}
      transport=TRANSLATIONS.get(row['transport'],row['transport'])
      reason=TRANSLATIONS.get(row['reason'],row['reason'])
      age=row.get('receipt_age_s')
      age_text='未收到' if age is None else '%.1f秒'%age
      source_age=row.get('source_age_s')
      source_age_text='无源时间' if source_age is None else '%.1f秒'%source_age
      source=row.get('source_kind','unknown')
      counts='收%d / 接%d / 拒%d'%(row.get('received',0),row.get('accepted',0),sum(row.get('dropped',{}).values()))
      status_text='有效' if row.get('source_valid') else '未知/无效'
      rows.append('<tr><th>'+html.escape(label)+'</th><td>'+html.escape(transport)+'</td><td title="'+html.escape(row['reason'])+'">'+html.escape(reason)+'</td><td>'+html.escape(age_text)+'</td><td>'+html.escape(source_age_text)+'</td><td>'+html.escape(source)+'</td><td>'+html.escape(counts)+'</td><td>'+status_text+'</td></tr>')
  body=''.join(rows) or '<tr><td colspan="8" data-reason="diagnostics_not_started">等待只读快照（diagnostics_not_started）</td></tr>'
  transport_state=TRANSLATIONS.get(state['transport']['reason'],state['transport']['reason'])
  navigation_state=TRANSLATIONS.get(state['navigation']['reason'],state['navigation']['reason'])
  return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    '<title>OP 助手与导航状态</title><style>body{font:15px system-ui;margin:1.5rem;color:#17202a}table{border-collapse:collapse;width:100%}th,td{padding:.55rem;border-bottom:1px solid #ccd1d1;text-align:left}th{white-space:nowrap}code{background:#eee;padding:.1rem .3rem}.unknown{color:#7d6608}</style>'
    '<h1>OP 助手与导航状态</h1><p>配置、持续状态、车道与 TBT 分层；显示源时钟缺失/断流，不把刚收到的旧协议包当成源数据有效。</p>'
    '<p>传输快照：'+html.escape(transport_state)+'；导航快照：'+html.escape(navigation_state)+'</p>'
    '<p>真实配置连接可独立成功。native地图显示key不决定助手TBT。既有MuMu捕获未出现真实TBT；请按本次快照判断当前来源。本页仅展示观测，不转发命令。</p>'
    '<table><thead><tr><th>层</th><th>传输</th><th>原因</th><th>最近接收</th><th>源数据时间</th><th>来源</th><th>计数</th><th>源时间有效</th></tr></thead><tbody>'
    +body+'</tbody></table><p>读取为只读快照；不会读取/写入 Params、配置或原始数据。</p></html>')
