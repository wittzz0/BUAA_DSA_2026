# 实时结果反馈

> 目标：用时0.022秒以内

| 文件名 | 描述 | 用时1 | 用时2 |
| --- | --- | --- | --- |
| retriever_v58_hashlocal.c | v56+hash-only本句TF表，跳过local word拷贝/memcmp | 0.028 | 0.028 |
| retriever_v59_rawscore_populate.c | v56+MAP_POPULATE/madvise预取页 | 0.031 | 0.033 |
| retriever_v60_wordcache.c | v58+按(hash,len)缓存stop/query判断，避免重复词lbuf写入 | SIGKILL | |
| retriever_v61_wordcache_struct.c | v60+分句阶段预计算结构相似度struct_score | 超时 | |
| retriever_v62_wordcache_topk.c | v61+K<=32时用有序Top-K数组替代heap+qsort | 超时 | |
| retriever_v63_nocopystop.c | v62+stopList mmap指针+长度，加载阶段不复制词 | 超时 | |
| retriever_v64_structscore.c | v58稳定主干+仅预计算结构相似度struct_score | 0.028 | 0.027 |
| retriever_v65_smalltopk.c | v58稳定主干+K<=32有序Top-K数组，保留语义上界剪枝 | 0.028 | 0.027 |
| retriever_v66_directcache.c | v58+直接映射覆盖式word cache，无线性探测/无满表死循环 | 0.028 | 0.027 |
| retriever_v67_directcache_combo.c | v66+结构预计算+K<=32快路径+stopList不复制 | 0.028 | 0.027 |
| retriever_v68_fusedscan.c | v67组合主干+融合句子切分和分词扫描，减少document二次扫描 | 0.025 | 0.025 |
| retriever_v69_ofast_fastparse.c | v68+Ofast pragma+手写alpha/K解析+内联heap_down | 0.027 | 0.028 |
| retriever_v70_wordcache1k.c | v68+direct word cache从8K缩到1K，降低缓存足迹 | 0.026 | 0.027 |
| retriever_v71_wordcache1k_ofast.c | v70+Ofast pragma+手写alpha/K解析+内联heap_down | 0.029 | 0.029 |
| retriever_v72_staticarena.c | v68+16MB静态BSS arena，避免128MB匿名mmap初始化/页表成本 | 0.025 | 0.025 |
| retriever_v73_stopread.c | v68+stopList使用静态缓冲read()，避免小文件mmap | 0.027 | 0.026 |
| retriever_v74_docread.c | v68+document使用16MB静态缓冲read()，测试文件mmap与read路径 | 0.028 | 0.026 |
| retriever_v75_lazystruct.c | v68+结构向量延迟到Top-K候选阶段计算，依靠结构上界剪枝 | 0.024 | 0.024 |
| retriever_v76_compactslots.c | v75+query哈希槽改为1-based unsigned short，删除q_slots启动memset | 0.025 | 0.025 |
| retriever_v77_compact_static_fastparse.c | v76+16MB静态arena+手写alpha/K解析，叠加启动路径优化 | 0.025 | 0.025 |
| retriever_v78_lazynorm.c | v75+仅query命中句回放计算语义TF范数，非命中句跳过本句TF哈希 | 0.026 | 0.024 |
| retriever_v79_lazynorm_compact.c | v78+compact query slots，组合lazy-norm与启动memset消除 | 0.025 | 0.026 |
| retriever_v80_floatscore.c | v75+评分阶段改用float ScoreEntry/alpha路径，降低heap和score运算成本 | 0.024 | 0.025 |
| retriever_v81_compactsentence.c | v75+句子元数据存document offset并去掉长期inv_norm字段，压缩Sentence | 0.025 | 0.022 |
| retriever_v82_scorearrays.c | v75+拆出raw_sem和结构特征数组，评分扫描避开输出元数据 | 0.025 | 0.025 |
| retriever_v83_lazynorm_hitfirst.c | v75+扫描阶段跳过本句TF哈希，仅query命中句重扫计算语义范数 | 0.026 | 0.025 |
| retriever_v84_compact_float.c | v81+float ScoreEntry/alpha评分路径，测试compact sentence与float heap组合 | 0.023 | 0.025 |
| retriever_v85_compact_scorearrays.c | v81+拆出raw_sem和结构特征数组，压缩输出元数据同时分离评分热数据 | 0.025 | 0.025 |
| retriever_v86_compact_prestruct.c | v81+预计算结构相似度struct_score，用单float替代7维结构数组 | 0.025 | 0.025 |
| retriever_v87_compact_qseen.c | v81+首次命中query词时累加q_norm，删除后置q_seen二次扫描 | 0.024 | 0.025 |
| retriever_v88_incrnorm.c | v87+句内TF范数扫描时增量维护，删除句末local TF二次求和 | 0.02377 | |
| retriever_v89_incrnorm_float.c | v88+float ScoreEntry/alpha评分路径，叠加历史v84优化 | 0.02343 | |
| retriever_v90_incrnorm_local4k.c | v89+每句local TF哈希表16K缩到4K，测试缓存局部性 | 0.02399 | |
| retriever_v91_incrnorm_local4k_wcache16k.c | v90+direct word cache扩大到16K，测试重复词缓存命中 | 0.02437 | |
| retriever_v92_slim_wordcache.c | v89+word cache去掉first/last键，减少命中路径字段和首尾小写读取 | 0.02362 | |
| retriever_v93_float_structaccum.c | v92+结构特征累计改float，减少扫描阶段double运算 | 0.02244 | |
| retriever_v94_local8k.c | v93+每句local TF哈希表16K缩到8K，测试折中缓存局部性 | 0.02327 | |
| retriever_v95_embedded_stop.c | v93+内置stopList静态哈希表，省运行时停用词文件解析 | 0.02252 | |
| retriever_v96_floatstruct_origcache.c | v89+仅结构特征累计改float，保留原word cache键 | 0.02411 | |
| retriever_v97_floatstruct_wcache16k.c | v96+direct word cache扩大到16K | 0.02468 | |
| retriever_v98_floatstruct_madvise.c | v96+document mmap后MADV_SEQUENTIAL顺序访问提示 | 0.02408 | |
| retriever_v99_floatstruct_embedded_stop.c | v96+内置stopList静态哈希表，保留原word cache键 | 0.02441 | |
| retriever_v100_branchhint.c | v93+direct word cache命中分支likely提示 | 0.02212 | 0.02487 |
| retriever_v101_unroll_struct.c | v93+手工展开7维结构相似度计算 | 0.02323 | 0.02275 |
| retriever_v102_wcache4k.c | v93+slim direct word cache缩到4K | 0.02266 | 0.02416 |
| retriever_v103_wcache16k.c | v93+slim direct word cache扩大到16K | 0.02281 | 0.02321 |
| retriever_v104_sephint.c | v100+分隔符判断unlikely提示 | 0.02263 | 0.02245 |
| retriever_v105_localhint.c | v100+每句local TF哈希探测unlikely提示 | 0.02245 | 0.02264 |
| retriever_v106_qidhint.c | v100+正文词命中query分支unlikely提示 | 0.02260 | 0.02287 |
| retriever_v107_allhints.c | v100+分隔符/local/query三类分支提示组合 | 0.02126 | 0.02270 |
| retriever_v108_prune_unused.c | v107+删除未使用静态存储(q_values/local_words等) | 0.02660 | |
| retriever_v109_faststdin.c | v107+手写stdin解析alpha和K，替代strtod/strtol | 0.02232 | |
| retriever_v110_nocopy_wordinfo.c | v107+document词cache miss路径不复制小写缓冲，直接lower_table比较 | 0.02255 | |
| retriever_v111_combo.c | v110+删除未使用静态存储+手写stdin解析组合 | 0.02337 | |
| retriever_v112_stamp16.c | v107+每句local hash stamp由int压缩为unsigned short，溢出清表 | 0.02295 | |
| retriever_v113_pack_wordcache.c | v107+word cache条目压缩为8字节，qid=-2表示stopword | 0.02167 | |
| retriever_v114_pack_stamp16.c | v113+16-bit local hash stamp组合 | 0.02363 | |
| retriever_v115_pack_stamp16_faststdin.c | v114+手写stdin解析组合 | 0.02231 | |
| retriever_v116_pack_lazysqrt.c | v113+无query命中句子跳过semantic norm sqrt | 0.02243 | |
| retriever_v117_pack_lazysqrt_noextrahints.c | v116+仅保留direct word cache分支提示 | 0.02256 | |
| retriever_v118_pack_lazysqrt_faststdin.c | v116+手写stdin解析 | 0.02320 | |
| retriever_v119_pack_lazysqrt_nocopy.c | v116+document词cache miss不复制小写缓冲 | 0.02322 | |
| retriever_v120_sentence_hot.c | v113+Sentence评分热字段前置，orig_off/orig_len后置 | 0.02347 | |
| retriever_v121_touched16.c | v113+sent_q_touched由int压缩为unsigned short | 0.02229 | |
| retriever_v122_invnorm_cache.c | v113+local_nsq倒数平方根懒缓存 | 0.02285 | |
| retriever_v123_hot_touched_cache.c | v122+Sentence热字段前置+sent_q_touched压缩组合 | 0.02237 | |
| retriever_v124_pack_wcache4k.c | v113+packed direct word cache缩到4K | 0.02328 | |
| retriever_v125_pack_wcache16k.c | v113+packed direct word cache扩大到16K | 0.02235 | |
| retriever_v126_always_inline.c | v113+热函数always_inline | 0.02396 | |
| retriever_v127_restrict_doc.c | v113+process_document文档指针restrict | 0.02261 | |
| retriever_v128_pack_only_wordhint.c | v113+仅保留packed word cache命中提示，移除其它分支提示 | 0.02402 | |
| retriever_v129_pack_no_hints.c | v113+移除全部分支预测提示 | 0.02219 | |
| retriever_v130_pack_ofast.c | v113+Ofast pragma | 0.02248 | |
| retriever_v131_pack_fastmath.c | v113+O3 fast-math pragma | 0.02344 | |
| retriever_v113_pack_wordcache.c | v113复测，同一时段验证稳定性 | 0.02191 | 0.02214 |
| retriever_v132_u64_wordcache.c | v113+word cache单uint64槽编码hash/len/qid | 0.02280 | |
| retriever_v133_u64_nohints.c | v132+移除全部分支提示 | 0.02325 | |
| retriever_v134_2way_wordcache.c | v113+2-way packed word cache，总槽数8192 | 0.02567 | |
| retriever_v135_u64_2way_wordcache.c | v132+2-way uint64 word cache | 0.03053 | |
| retriever_v136_pack_embedded_stop.c | v113+内置stopList静态哈希表 | 0.02437 | |
| retriever_v137_compact_qslots.c | v113+q_slots改为1-based unsigned short并删除启动memset | 0.02189 | |
| retriever_v138_compact_qslots_faststdin.c | v137+手写stdin解析 | 0.02286 | |
| retriever_v139_compact_qslots_embedded.c | v137+内置stopList静态哈希表 | 0.02310 | |
| retriever_v140_compact_nohints.c | v137+移除全部分支预测提示 | 0.02183 | |
| retriever_v141_compact_only_wordhint.c | v137+仅保留packed word cache命中提示 | 0.02178 | |
| retriever_v142_compact_wcache16k.c | v137+packed word cache扩大到16K | 0.02254 | |
| retriever_v143_compact_wcache16k_nohints.c | v143+16K packed word cache且移除全部分支提示 | 0.02279 | |
| retriever_v144_query_fused.c | v141+query结构字符统计并入分词扫描 | 0.02404 | |
| retriever_v145_query_fused_faststdin.c | v144+手写stdin解析 | 0.02249 | |
| retriever_v146_query_fused_nohints.c | v140+query结构字符统计并入分词扫描 | 0.02211 | |
| retriever_v147_query_fused_prune.c | v144+删除未使用静态存储 | 0.02245 | |
| retriever_v141_compact_only_wordhint.c | v141复测，同一时段验证稳定性 | 0.02273 | |
| retriever_v113_pack_wordcache.c | v113复测，当前时段基线 | 0.02283 | |
| retriever_v148_deferlocal.c | v113+延迟local TF哈希，句子首次命中query后回放pending hash/len | 0.02570 | |
| retriever_v149_deferlocal_compact_wordhint.c | v141+延迟local TF哈希 | 0.02260 | |
| retriever_v150_deferlocal_compact_allhints.c | v137+延迟local TF哈希 | 0.02423 | |
| retriever_v151_deferlocal_compact_nohints.c | v140+延迟local TF哈希 | 0.02213 | |
| retriever_v152_eff_outside.c | v141+文档词循环中s_eff按词长一次性累计 | 0.02167 | |
| retriever_v153_charcmp.c | v152+文档词循环用直接字符比较和vowel lookup替代char_flags位提取 | 0.02528 | |
| retriever_v154_charcmp_querycmp.c | v153+query分词也使用vowel lookup | 0.02247 | |
| retriever_v155_charcmp_nohints.c | v140+直接字符比较和s_eff按词长累计 | 0.02288 | |
| retriever_v156_eff_outside_nohints.c | v140+文档词循环中s_eff按词长一次性累计 | 0.02329 | |
| retriever_v157_eff_outside_allhints.c | v137+文档词循环中s_eff按词长一次性累计 | 0.02251 | |
| retriever_v158_eff_touched16.c | v152+sent_q_touched由int压缩为unsigned short | 0.02224 | |
| retriever_v159_eff_punct_apostrophe.c | v152+word-loop内部标点计数改为ch==apostrophe | 0.02245 | |
| retriever_v160_no_rawsem_zero.c | v152+skip default raw_sem zero store | 0.02169 | |
| retriever_v161_no_empty_sv_memset.c | v152+skip empty sentence sv memset | 0.02299 | |
| retriever_v162_no_zero_stores.c | v152+skip raw_sem and empty sv zero stores | 0.02183 | |
| retriever_v163_eff_prune_unused.c | v152+remove unused static storage | 0.02232 | |
| retriever_v164_skip_nohit_sqrt.c | v160+skip local sqrt when sentence has no query terms | 0.02377 | |
| retriever_v165_prune_skip_nohit_sqrt.c | v163+skip local sqrt when sentence has no query terms | 0.02209 | |
| retriever_v166_sem_scale.c | v160+precompute alpha*q semantic scale in final scoring | 0.02340 | |
| retriever_v167_skip_nohit_semscale.c | v164+precompute alpha*q semantic scale | 0.02226 | |
| retriever_v168_skip_rawdot_check.c | v165+guard local sqrt by raw_dot != 0 | 0.02168 | |
| retriever_v169_prune_skip_nohit_no_rawzero.c | v165+skip default raw_sem zero store | 0.02099 | |
| retriever_v170_retest_v160.c | current-period retest of v160 | 0.02148 | |
| retriever_v171_retest_v152.c | current-period retest of v152 | 0.02161 | |
| retriever.c | current best submitted version | 0.02140 | |
| retriever_v173_struct_cache_keep_sv.c | v169+cache struct score, keep sv; 2-run avg | 0.02275 | runs=0.02260,0.02289 |
| retriever_v174_struct_score_compact.c | v169+compact Sentence with precomputed struct score; 2-run avg | 0.02194 | runs=0.02236,0.02151 |
| retriever_v175_rawdot_no_rawzero.c | v169+raw_dot guard without raw_sem zero store; 2-run avg | 0.02268 | runs=0.02259,0.02276 |
| retriever_v176_struct_compact_rawdot.c | v174+raw_dot guard; 2-run avg | 0.02159 | runs=0.02084,0.02234 |
| retriever_v177_rawsem_array.c | v169+split raw_sem into contiguous array; 2-run avg | 0.02181 | runs=0.02167,0.02195 |
| retriever_v178_rawsem_array_semscale.c | v177+precompute alpha*q semantic scale; 2-run avg | 0.02286 | runs=0.02179,0.02393 |
| retriever_v179_split_sem_struct_arrays.c | split raw_sem and precomputed struct arrays; 2-run avg | 0.02257 | runs=0.02386,0.02128 |
| retriever_v180_rawsem_array_sptr.c | v177+cache Sentence pointer for struct score; 2-run avg | 0.02218 | runs=0.02270,0.02165 |
| retriever_v181_wordcache_16k.c | v169+16K direct word cache; 2-run avg | 0.02126 | runs=0.02083,0.02168 |
| retriever_v182_wordcache_4k.c | v169+4K direct word cache; 2-run avg | 0.02241 | runs=0.02242,0.02240 |
| retriever_v183_no_lbuf_terminator.c | v169+omit lowercase buffer terminator on cache miss; 2-run avg | 0.02127 | runs=0.02075,0.02179 |
| retriever_v184_wordcache16_no_lbuf0.c | v181+omit lowercase buffer terminator; 2-run avg | 0.02161 | runs=0.02222,0.02100 |
| retriever_v185_wordcache_32k.c | v169+32K direct word cache; 2-run avg | 0.02131 | runs=0.02096,0.02165 |
| retriever_v186_wordcache16_len5.c | v181+cache index h^(len<<5); 2-run avg | 0.02189 | runs=0.02205,0.02173 |
| retriever_v187_wordcache16_mixshift.c | v181+cache index h^(h>>16)^len*131; 2-run avg | 0.02221 | runs=0.02192,0.02250 |
| retriever_v188_wordcache8_mixshift.c | v169+8K cache index h^(h>>16)^len*131; 2-run avg | 0.02252 | runs=0.02216,0.02288 |
| retriever.c | same-period retest of current v169; 2-run avg | 0.02194 | runs=0.02158,0.02230 |
| archived/retriever_v181_wordcache_16k.c | same-period retest of v181; 2-run avg | 0.02176 | runs=0.02150,0.02202 |
| archived/retriever_v183_no_lbuf_terminator.c | same-period retest of v183; 2-run avg | 0.02274 | runs=0.02364,0.02183 |
| retriever_v189_deferlocal64.c | v169+defer local TF until query hit, cap64; 2-run avg | 0.02319 | runs=0.02178,0.02459 |
| retriever_v190_deferlocal64_wordcache16.c | v189+16K word cache; 2-run avg | 0.02290 | runs=0.02203,0.02377 |
| retriever_v191_deferlocal16.c | v169+defer local TF cap16; 2-run avg | 0.02303 | runs=0.02376,0.02230 |
| retriever_v192_deferlocal128.c | v169+defer local TF cap128; 2-run avg | 0.02204 | runs=0.02229,0.02179 |
| retriever_v193_qfilter64k.c | invalid first submit before fix: output error | n/a | invalid wall=0.02338 |
| retriever_v193_qfilter64k.c | v169+64K query hash prefilter; 2-run avg | 0.02178 | runs=0.02171,0.02184 |
| retriever_v194_qfilter64k_wordcache16.c | v193+16K word cache; 2-run avg | 0.02145 | runs=0.02153,0.02137 |
| retriever_v195_qfilter32k.c | v169+32K query hash prefilter; 2-run avg | 0.02256 | runs=0.02326,0.02186 |
| retriever_v196_qfilter64k_2hash.c | v169+64K two-hash query prefilter; 2-run avg | 0.02321 | runs=0.02268,0.02373 |
| retriever_v197_qfilter_wc16_no_lbuf0.c | v194+omit lowercase buffer terminator; 2-run avg | 0.02154 | runs=0.02201,0.02106 |
| retriever_v198_qfilter_wc16_rawsem_array.c | v194+split raw_sem into contiguous array; 2-run avg | 0.02184 | runs=0.02268,0.02100 |
| retriever_v199_qfilter_wc16_struct_compact.c | v194+precomputed compact structure score; 2-run avg | 0.02128 | runs=0.02074,0.02182 |
| retriever_v200_qfilter_wc16_rawsem_scale.c | v198+precompute alpha*q semantic scale; 2-run avg | 0.02185 | runs=0.02104,0.02265 |
| archived/retriever_v199_qfilter_wc16_struct_compact.c | same-period retest of v199; 2-run avg | 0.02201 | runs=0.02167,0.02234 |
| retriever_v201_stopfilter64k.c | v169+64K stopword hash prefilter; 2-run avg | 0.02079 | runs=0.02066,0.02091 |
| retriever_v202_stopfilter64k_wc16.c | v201+16K word cache; 2-run avg | 0.02159 | runs=0.02185,0.02132 |
| retriever_v203_stopfilter32k.c | v169+32K stopword hash prefilter; 2-run avg | 0.02213 | runs=0.02204,0.02222 |
| retriever_v204_stopfilter_qfilter_wc16.c | v201+query filter+16K word cache; 2-run avg | 0.02210 | runs=0.02203,0.02217 |
| retriever_v205_stopfilter128k.c | v201+128K stopword hash prefilter; 2-run avg | 0.02106 | runs=0.02078,0.02133 |
| retriever_v206_stopfilter64k_mix.c | v201+mixed stopfilter index h^(h>>16); 2-run avg | 0.02184 | runs=0.02140,0.02227 |
| retriever_v207_stopfilter_no_lbuf0.c | v201+omit lowercase buffer terminator on cache miss; 2-run avg | 0.02142 | runs=0.02133,0.02150 |
| retriever_v208_stopfilter_struct_compact.c | v201+precomputed compact structure score; 2-run avg | 0.02138 | runs=0.02114,0.02162 |
| retriever_v209_stopfilter_early_skip.c | v201+cache-miss early skip when stopfilter false and query first slot empty; 2-run avg | 0.02207 | runs=0.02108,0.02305 |
| retriever_v210_early_skip_no_lbuf0.c | v209+omit lowercase buffer terminator; 2-run avg | 0.02177 | runs=0.02135,0.02219 |
| retriever_v211_early_skip_hashlen.c | v201+cache-miss early skip using stopfilter and full query hash+len preprobe; 2-run avg | 0.02084 | runs=0.01997,0.02171 |
| retriever_v212_early_skip_bytefilter.c | v209+byte stopword filter table; 2-run avg | 0.02142 | runs=0.02199,0.02084 |
| retriever_v213_v211_wc4k.c | v211+4K direct word cache; 2-run avg | 0.02235 | runs=0.02122,0.02348 |
| retriever_v214_v211_wc16k.c | v211+16K direct word cache; 2-run avg | 0.02168 | runs=0.02176,0.02160 |
| retriever_v215_v211_stop128k.c | v211+128K stopword hash prefilter; 2-run avg | 0.02151 | runs=0.02173,0.02128 |
| retriever_v216_v211_no_lbuf0.c | v211+omit lowercase buffer terminator on cache miss; 2-run avg | 0.02187 | runs=0.02142,0.02232 |
| retriever_v217_v201_no_structzero_branch.c | v201+remove structure zero branch in score path; 2-run avg | 0.02133 | runs=0.02113,0.02153 |
| retriever_v218_v201_scaled_struct.c | v201+pre-scale query structure vector; 2-run avg | 0.02171 | runs=0.02253,0.02089 |
| retriever_v219_v211_no_structzero_branch.c | v211+remove structure zero branch in score path; 2-run avg | 0.02165 | runs=0.02312,0.02018 |
| retriever_v220_v211_scaled_struct.c | v211+pre-scale query structure vector; 2-run avg | 0.02132 | runs=0.02054,0.02209 |
| archived/retriever_v201_stopfilter64k.c | same-period retest of v201 stopfilter baseline; 2-run avg | 0.02251 | runs=0.02368,0.02134 |
| archived/retriever_v211_early_skip_hashlen.c | same-period retest of v211 early hashlen skip; 2-run avg | 0.02099 | runs=0.02077,0.02120 |
| retriever_v221_inline_query_maybe.c | v211+inline query hashlen preprobe in word_info; 2-run avg | 0.02100 | runs=0.02125,0.02074 |
| retriever_v222_qtf_sq.c | v211+precompute q_tf squared for q_nsq accumulation; 2-run avg | 0.02135 | runs=0.02173,0.02096 |
| retriever_v223_no_early_hints.c | v211+remove branch hints from early hashlen preprobe; 2-run avg | 0.02116 | runs=0.02107,0.02124 |
| retriever_v224_split_early_skip.c | v211+split early skip condition into nested checks; 2-run avg | 0.02135 | runs=0.02099,0.02171 |
| retriever_v225_v211_struct_compact.c | v211+compact Sentence with precomputed structure score; 2-run avg | 0.02139 | runs=0.02124,0.02153 |
| retriever_v226_v221_struct_compact.c | v221+compact Sentence with precomputed structure score; 2-run avg | 0.02124 | runs=0.02108,0.02140 |
| retriever_v227_inline_goto_needed.c | v221+direct goto from inline query preprobe | n/a | compile error on judge |
| retriever_v228_doc_map_populate.c | v211+MAP_POPULATE for document mmap; 2-run avg | 0.02058 | runs=0.02147,0.01969 |
| retriever_v229_doc_madvise_seq.c | v211+madvise(MADV_SEQUENTIAL) for document mmap; 2-run avg | 0.02073 | runs=0.02064,0.02081 |
| retriever_v230_stop_read_arena.c | v211+read stopList into arena buffer instead of mmap; 2-run avg | 0.02072 | runs=0.02088,0.02056 |
| retriever_v231_populate_madvise.c | v211+MAP_POPULATE+madvise sequential; 2-run avg | 0.02120 | runs=0.02178,0.02061 |
| retriever_v232_stopread_populate.c | v230+MAP_POPULATE for document mmap; 2-run avg | 0.02116 | runs=0.02086,0.02145 |
| retriever_v233_stopread_madvise.c | v230+madvise sequential for document mmap; 2-run avg | 0.02324 | runs=0.02186,0.02462 |
| retriever_v234_stopread_populate_madvise.c | v230+MAP_POPULATE+madvise sequential; 2-run avg | 0.02146 | runs=0.02134,0.02157 |
| archived/retriever_v211_early_skip_hashlen.c | same-period retest vs I/O variants; 2-run avg | 0.02101 | runs=0.02083,0.02119 |
| archived/retriever_v228_doc_map_populate.c | same-period retest vs v211/v229/v230; 2-run avg | 0.02110 | runs=0.02097,0.02123 |
| archived/retriever_v229_doc_madvise_seq.c | same-period retest vs v211/v228/v230; 2-run avg | 0.02154 | runs=0.02164,0.02143 |
| archived/retriever_v230_stop_read_arena.c | same-period retest vs v211/v228/v229; 2-run avg | 0.02083 | runs=0.02129,0.02036 |
| retriever_v235_stopread_inline_query.c | v230+inline query hashlen preprobe in word_info; 2-run avg | 0.02136 | runs=0.02178,0.02094 |
| retriever_v236_stopread_no_hints.c | v230+remove branch hints from early hashlen preprobe; 2-run avg | 0.02202 | runs=0.02331,0.02072 |
| retriever_v237_stopread_docread.c | v230+read document into arena buffer instead of mmap; 2-run avg | 0.02210 | runs=0.02231,0.02189 |
| retriever_v238_no_unroll.c | v230+remove unroll-loops pragma; 2-run avg | 0.02072 | runs=0.02093,0.02051 |
| retriever_v239_o2_pragma.c | v230+O2 pragma instead of O3; 2-run avg | 0.02282 | runs=0.02265,0.02299 |
| retriever_v240_no_target_pragma.c | v230+remove GCC target pragma; 2-run avg | 0.02083 | runs=0.02113,0.02052 |
| retriever_v241_stack_protector_default.c | v230+remove no-stack-protector pragma; 2-run avg | 0.02127 | runs=0.02130,0.02124 |
| retriever_v242_nounroll_notarget.c | v238+remove GCC target pragma; 2-run avg | 0.02106 | runs=0.02140,0.02071 |
| retriever_v243_nounroll_populate.c | v238+MAP_POPULATE for document mmap; 2-run avg | 0.02178 | runs=0.02144,0.02212 |
| retriever_v244_nounroll_madvise.c | v238+madvise sequential for document mmap; 2-run avg | 0.02110 | runs=0.02059,0.02161 |
| retriever_v245_no_optimize_pragma.c | v238+remove GCC optimize pragma; 2-run avg | 0.02472 | runs=0.02321,0.02623 |
| archived/retriever_v238_no_unroll.c | 4-run retest current best; first pair avg | 0.01968 | runs=0.01978,0.01958 |
| archived/retriever_v238_no_unroll.c | 4-run retest current best; second pair avg | 0.02133 | runs=0.02273,0.01992 |
| archived/retriever_v238_no_unroll.c | 4-run retest current best; overall avg | 0.02050 | runs=0.01978,0.01958,0.02273,0.01992 |
| retriever.c | final same-source retest of current v238 root; 2-run avg | 0.02096 | runs=0.02260,0.01931 |
| retriever_v246_nounroll_local8k.c | v238+local hash size 8192; 2-run avg | 0.02032 | runs=0.02001,0.02063 |
| retriever_v247_nounroll_wordidx_hash.c | v238+pure hash word cache index; 2-run avg | 0.01986 | runs=0.02052,0.01920 |
| retriever_v248_nounroll_always_inline.c | v238+always_inline hot lookup helpers; 2-run avg | 0.02101 | runs=0.02022,0.02180 |
| retriever_v249_nounroll_no_wordhint.c | v238+remove word cache hit branch hint; 2-run avg | 0.02051 | runs=0.02036,0.02066 |
| retriever.c | final same-source retest of current v247 root; 2-run avg | 0.02028 | runs=0.01875,0.02180 |
| retriever_v250_v247_local8k.c | v247+local hash size 8192; 2-run avg | 0.01971 | runs=0.01955,0.01987 |
| retriever_v251_v247_no_wordhint.c | v247+remove word cache hit branch hint; 2-run avg | 0.01942 | runs=0.01919,0.01964 |
| retriever_v252_v247_populate.c | v247+MAP_POPULATE for document mmap; 2-run avg | 0.02061 | runs=0.02088,0.02033 |
| retriever_v253_v247_no_target.c | v247+remove GCC target pragma; 2-run avg | 0.01945 | runs=0.01938,0.01951 |
| retriever.c | final same-source retest of current v251 root; 2-run avg | 0.02024 | runs=0.01989,0.02058 |
| retriever.c | final same-source retest of current v253 root; 2-run avg | 0.02005 | runs=0.02057,0.01952 |
| retriever.c | final same-source retest of current v250 root; 2-run avg | 0.01946 | runs=0.01923,0.01969 |
