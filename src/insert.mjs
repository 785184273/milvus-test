import dotenv from 'dotenv'
import { OpenAIEmbeddings } from '@langchain/openai'
import { MilvusClient, DataType, MetricType, IndexType } from '@zilliz/milvus2-sdk-node'
import path from 'path'

const envPath = path.resolve(import.meta.dirname, '../.env')

dotenv.config({
  path: envPath
})

const COLLECTION_NAME = 'ai_diary'
const VECTOR_DIM = 1024

const embedding = new OpenAIEmbeddings({
  apiKey: process.env.OPEN_AI_API_KEY,
  model: process.env.OPEN_AI_EMBEDDING_MODEL,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL
  },
  dimensions: VECTOR_DIM
})

// 获取向量
const getEmbedding = async (text) => {
  return await embedding.embedQuery(text)
}

// 连接 Milvus
const client = new MilvusClient({
  address: 'localhost:19530'
})

// 主函数
const main = async () => {
  try {
    console.log('Connection to Milvus...')
    await client.connectPromise
    console.log('✓ Connected\n')

    console.log('Creating collection...')

    // 创建collection
    await client.createCollection({
      collection_name: COLLECTION_NAME,
      description: '我的日记集合',
      fields: [
        { name: 'id', data_type: DataType.VarChar, max_length: 50, is_primary_key: true, autoID: false },
        { name: 'vector', data_type: DataType.FloatVector, dim: VECTOR_DIM },
        { name: 'content', data_type: DataType.VarChar, max_length: 5000 },
        { name: 'date', data_type: DataType.VarChar, max_length: 50 },
        { name: 'mood', data_type: DataType.VarChar, max_length: 50 },
        { name: 'tags', data_type: DataType.Array, element_type: DataType.VarChar, max_capacity: 10, max_length: 50 }
      ]
    })
    console.log('Collection created')

    console.log('Creating index...')
    // 创建索引
    await client.createIndex({
      collection_name: COLLECTION_NAME,
      field_name: 'vector',
      index_name: 'my_vector_index',
      index_type: IndexType.IVF_FLAT,
      params: {
        nlist: 1024
      },
      metric_type: MetricType.COSINE
    })
    console.log('Index created')

    // 插入日记数据
    console.log('\nInserting diary entries...')
    const diaryContents = [
      {
        id: 'diary_001',
        content: '今天天气很好，去公园散步了，心情愉快。看到了很多花开了，春天真美好。',
        date: '2026-01-10',
        mood: 'happy',
        tags: ['生活', '散步']
      },
      {
        id: 'diary_002',
        content: '今天工作很忙，完成了一个重要的项目里程碑。团队合作很愉快，感觉很有成就感。',
        date: '2026-01-11',
        mood: 'excited',
        tags: ['工作', '成就']
      },
      {
        id: 'diary_003',
        content: '周末和朋友去爬山，天气很好，心情也很放松。享受大自然的感觉真好。',
        date: '2026-01-12',
        mood: 'relaxed',
        tags: ['户外', '朋友']
      },
      {
        id: 'diary_004',
        content: '今天学习了 Milvus 向量数据库，感觉很有意思。向量搜索技术真的很强大。',
        date: '2026-01-12',
        mood: 'curious',
        tags: ['学习', '技术']
      },
      {
        id: 'diary_005',
        content: '晚上做了一顿丰盛的晚餐，尝试了新菜谱。家人都说很好吃，很有成就感。',
        date: '2026-01-13',
        mood: 'proud',
        tags: ['美食', '家庭']
      }
    ]

    console.log('Generating embeddings...');

    const diaryData = await Promise.all(
      diaryContents.map(async (item) => {
        return {
          ...item,
          vector: await getEmbedding(item.content)
        }
      })
    )

    const insertResult = await client.insert({
      collection_name: COLLECTION_NAME,
      fields_data: diaryData
    })

    console.log(`✓ Inserted ${insertResult.insert_cnt} records\n`);

  } catch (err) {
    console.log('err: ', err)
  }
}

main()

